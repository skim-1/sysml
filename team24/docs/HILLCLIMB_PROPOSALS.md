# Hill-climbing proposals (revised Dec 3, 2026)

> **Status Dec 6:** outcomes of these proposals and of the later ideas
> (work stealing, targeted stealing, weight prefetch, all-reduce granularity,
> early next-pass dispatch, cross-pass pipelining bound) are recorded in
> [FINDINGS.md](../FINDINGS.md). Weight prefetch was not established (+0.9% at
> 128 KB); the largest supported change came from all-reduce task granularity,
> which this list did not anticipate.

Every idea below was checked against the MPK source, the compiled task graph
of the benchmark workload, and Ravnoor's experiment archive before being
listed. Scope: MPK scheduler overheads on dense models (Qwen3-8B, batch 1,
115-token prompt, 3 tokens, 4 A100s; 100 workers, 8 scheduler blocks).

## Why the gap is not scheduler overhead

From the trace attribution (4 GPUs, long prompt, ms per worker): the
work-bound gap is 111.4 ms, of which 82.5 ms is waiting on unfinished inputs;
queue/load is 1.6 ms and signaling 4.6 ms. Speedups therefore have to change
*what workers wait for*, not how fast the scheduler hands out tasks.

## What the compiled task graph shows (one GPU of four, per pass)

29,948 tasks and 11,338 dependency events. Producers per consumer, by stage:

| Producer -> consumer | Producers waited on | Tasks in stage |
|---|---|---|
| gate/up projection -> SiLU | 2 (matching tiles only) | 96 -> 48 |
| QKV projection -> attention | 12 (its KV head's tiles) | **24** -> **2** |
| attention -> output projection | 2 (both attention tasks) | 2 -> 64 |
| SiLU -> down projection | 48 (all) | 48 -> 64 |
| all-reduce -> RMSNorm | 64 (all) | 64 -> **8** |
| RMSNorm -> next projection | 8 (all) | 8 -> 24 or 96 |
| send -> reduce | 3 (one per peer GPU) | |

The narrow stages (24 QKV tasks, 2 attention tasks, 8 RMSNorm tasks on 100
workers) are where most workers sit idle.

## Status of the earlier ideas

| Idea | Status | Evidence |
|---|---|---|
| Finer-grained dependencies | **Already MPK behavior** | Events are built from tensor partitions; each consumer waits only on the tiles it reads. Remaining wide fan-ins (output/down projection, RMSNorm) sum over every input. |
| Send-first communication priority | **Already FIFO behavior** | Ravnoor's communication-order repair changed **0** queue positions: FIFO already sends before it reduces. |
| Code generation / inlining (explain zero-split) | **Largely explored** | Function outlining (-1.04 ms), argument references (slower), shared worker state (-0.72 ms, inconclusive) were tested. Zero-split itself reproduces (+1.75% on Dec 3). |
| Split-KV attention | **Exists but not usable here** | Ampere split-KV kernels exist but are not wired for A100, and the demo uses `max(1, seq_len // 256)` = 1 KV chunk at 118 tokens. |
| Weight prefetch during the wait | **New, implemented** | Branch `team24/weight-prefetch`, job 62575690. |
| Work stealing | **New, implemented** | 175.3 ms vs 153.2 ms FIFO on the same node (about 14% slower). |
| Targeted stealing | **New, not implemented** | Today's counters: ~460K steals and ~13M empty scans per invocation. |

## Revised list of proposed speedups

Ranked by expected payoff per unit of work. "Existing" means the code path is
already in MPK and the experiment is mostly configuration.

| # | Proposal | Status | Work | Why it might help |
|---|---|---|---|---|
| 1 | **Weight prefetch while waiting** (128 KB and 512 KB per task) | New, implemented, queued | Done | GEMMs at batch 1 are bandwidth bound; HBM is underused during the 82.5 ms of waiting. |
| 2 | **Fuse SiLU into the down projection** (`silu_mul_linear_with_residual`) | Existing, disabled | Demo switch | Removes one wait stage per layer (48-task SiLU then 48-wide fan-in); 36 layers x 17 passes. Uses an older non-CUTLASS GEMM, so it may be slower per task. |
| 3 | **Fuse RMSNorm into the next projection** (`rmsnorm_linear`) | Existing, commented out | Demo switch | Removes the 8-task RMSNorm stage before QKV and gate/up, two per layer. Same GEMM caveat as #2. |
| 4 | **Wider QKV stage: 32-column tiles (48 tasks instead of 24)** | New | Small: demo grid + kernel validity check | QKV uses 24 of 100 workers; halving tile width roughly halves stage time if the 32-column CUTLASS tile is valid (16 is not). |
| 5 | **Split attention per query-head pair** | New | Medium: kernel change | Only 2 attention tasks per GPU gate 64 output-projection tasks. |
| 6 | **Targeted stealing** (SiLU tasks only, after a wait threshold) | New | Small, builds on stealing | Ravnoor's analysis found the only viable steal candidates were SiLU tasks; removes the per-task claim cost elsewhere. |

Not worth repeating: ready-first and priority ordering, the readiness bitmap,
SM lending, worker/scheduler totals, descriptor prefetch, polling backoff,
counter layout and width, queue specialization (all in Ravnoor's ledger).

## Measurement rules

- Compare each candidate with FIFO in the same job, alternating order;
  report median of process medians and the paired difference.
- Use 40 GB A100 nodes (`-C gpu&hbm40g`) to match Ravnoor's hardware.
- Use one harness for both arms: the documented helper with
  `--snapshot-dir` measured 153.2 ms vs 145.1 ms without snapshots on the
  same node.
- Check tokens on every run; fused-task variants (#2, #3) change GEMM
  kernels and need the tensor snapshot comparison as well.

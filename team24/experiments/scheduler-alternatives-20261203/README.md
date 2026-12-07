# Scheduler alternatives: work stealing, hierarchy, and the policy matrix

Dec 3–6, 2026. Implements the brief's work-stealing and hierarchical
alternatives in MPK and benchmarks every requested alternative against FIFO
on the same workload as Ravnoor's confirmation: Qwen3-8B, batch 1, 115-token
prompt, 3 generated tokens, 100 workers, 8 scheduler blocks, 100 LM-head
partitions, 2 communication buffers, local-readiness check on, 10 warmups +
30 measured invocations per process.

## What was implemented

`include/mirage/persistent_kernel/work_stealing.cuh` plus the worker loop in
`persistent_kernel.cuh`; selected with `--runtime-policy`:

| Policy | Behavior |
|---|---|
| `steal` | When a worker's queue head is not ready, warp 0 scans up to 8 other workers (4 queue slots each, one candidate per lane) for a dependency-ready task of a whitelisted compute type, claims it with `atomicMax` on a per-task iteration word, and the block runs it. Owners claim stealable tasks the same way and skip stolen ones. |
| `steal_group` | Same, but victims come from the worker's own group of 12 first; other groups only after 4 empty scans. |
| `hierarchical_steal` | `steal_group` plus Ravnoor's GPU-0 pass-admission coordinator across GPUs. |
| `steal_targeted` | Low-overhead variant: SiLU tasks only by default (`MPK_STEAL_TYPE_MASK`), first scan after ~2 us of waiting, exponential backoff, at most one steal per blocked head, counters in registers written once at exit. |

Never stolen: control tasks, sends, reductions, argmax, and any task whose
dependency or completion event is an NVSHMEM event. Claim words and
per-worker heads reset every invocation. Profiler slot 19 records the steal
decision (`worker_steal_decision`).

## Results (`results/`)

Every arm produced tokens `[151667, 198, 32313]`. In every stealing run the
stolen count equals the owner-skipped count (each stolen task ran once and its
owner skipped it).

**Paired, 40 GB node, 3 FIFO/candidate pairs each** (`paired-40gb-job62574941.csv`):

| Policy | FIFO | Candidate | Change | Paired benefit (95% CI) |
|---|---:|---:|---:|---|
| zero-split (Ravnoor's) | 155.41 | 152.71 | −1.74% | +2.52 ms [+1.17, +3.86] |
| hierarchical (GPU-0 admission) | 155.23 | 154.71 | −0.34% | +0.23 ms [−1.32, +1.79] |
| steal | 156.16 | 183.19 | +17.31% | −27.31 ms [−29.61, −25.00] |
| steal_group | 155.11 | 185.43 | +19.55% | −30.00 ms [−31.18, −28.82] |
| hierarchical_steal | 154.75 | 185.74 | +20.03% | −30.39 ms [−33.46, −27.32] |

**Targeted stealing and ablations, 40 GB node, 3 rotated rounds** (`targeted-40gb-job62593081.csv`):

| Arm | Median | vs FIFO (155.35 ms) | Steals per invocation |
|---|---:|---:|---:|
| steal_targeted_none (nothing stealable) | 164.99 | +6.2% | 0 |
| steal_targeted (SiLU only) | 168.62 | +8.5% | ~10,000 |
| steal_targeted_all (all types, same mechanisms) | 183.04 | +17.8% | ~186,000 |
| steal (original) | 183.05 | +17.8% | ~463,000 |

1 GPU: steal_targeted 256.0 vs FIFO 247.9 ms (+3.3%).

**Full matrix, 80 GB node, 3 rotated rounds** (`matrix-80gb-job62560345.csv`; FIFO 144.85 ms on 4 GPUs, 212.57 ms on 1 GPU):

| Policy | 4 GPUs | 1 GPU |
|---|---:|---:|
| zero-split | −1.62% | n/a |
| hierarchical | −0.43% | n/a |
| unified lending (4 blocks) | +12.33% | n/a |
| steal | +21.05% | +14.15% |
| steal_group | +22.11% | +19.32% |
| hierarchical_steal | +22.39% | n/a |
| published bitmap | +34.04% | +10.24% |

Weight prefetch results are on branch `team24/weight-prefetch`.

## Why stealing loses

The decision path adds fixed work to every task (warp-0 polling with
shuffles, an extra block barrier, a per-task head publish, an owner claim
atomic per stealable task): +6.2% with nothing stealable. Each steal then
costs more than it can save: ready producers start a median 1.85 us after
becoming ready, and handoffs cost about 1.06 us (`team24/handoff-latency`).
On this dense workload stealing can at best break even; it is better suited
to skewed task sizes such as MoE expert tiles.

## Files

- `run-arm.sh`: one benchmark process per arm (`fifo zero_split bitmap
  lending steal steal_group hierarchical hierarchical_steal steal_targeted
  steal_targeted_all steal_targeted_none`; `PROFILE=1` for assigned-profiler
  runs).
- `bench.sh`, `bench-paired.sh`, `job*.sbatch`: matrix, paired and targeted
  jobs. `summarize.py`: per-process medians and steal counters.
  `profile_gap.py`: work-bound gap and phase accounting from profiler CSVs.
- `activate-tmp.sh`, `pack-tmp.sh`: node-local environment (see FINDINGS,
  "Environment changes"). `local_env.sh`, `stage_local.py`, `prewarm.py`,
  `smoke_then_bench.sh`: an earlier staging approach from the same day.
- Raw runs: `$PSCRATCH/team24-mpk/sched-alt/`.

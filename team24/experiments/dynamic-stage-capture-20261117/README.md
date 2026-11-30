# First differing stage: local contribution of a reduction

Job `61513669` completed with exit 0 in 8:39 on four A100 GPUs. Each of three fresh MPI process groups ran six invocations of the same 115-token prompt, generating three tokens. FIFO and dynamic used 100 logical workers and 108 physical CTAs. All task/iteration counts and logical-worker assignments passed, with no descriptor-guard failures.

## Observed boundary

In dynamic case 2, trial 0, GPU 1, graph iteration 16, reduction **354** is that GPU’s first differing compute output. It produces a tile of `attn_allreduce_out` in layer 0. Its local producer is task **98**, assigned to borrowed logical worker **96**; the reduction runs on permanent logical worker **52**.

- Task 98’s post-compute fingerprint matches FIFO.
- Each of the three remote inputs matches its corresponding producer and before-send fingerprint, which also match FIFO.
- Reduction 354’s local-input fingerprint differs from task 98’s recorded output.
- Reduction 354’s output differs from FIFO. Other GPUs first differ later, at MLP reduction 765 in the same iteration.

`first-boundary-witness.json` contains the two fingerprints for each contribution. Fingerprint inequality establishes different sampled bytes; equality is not an absolute byte-for-byte proof because hashes can collide. These are samples around task execution, not cycle-accurate timestamps of individual arithmetic loads.

## Batch results

| Case | Wrong-token invocations | Rank trials with differing stage outputs | Local-input fingerprint mismatches |
|---|---:|---:|---:|
| FIFO reference | 0 / 6 | 0 / 24 | 0 |
| Dynamic, fresh compile | 0 / 6 | 24 / 24 | 36 |
| Dynamic, reused compile in fresh process | 1 / 6 | 4 / 24 | 3 |

No captured remote input differed from its sender in this batch. A local-input mismatch can be observed before a later correct read, so mismatch counts are not counts of wrong arithmetic outputs or independent invocations. The concrete boundary above has both an input mismatch and an output mismatch. Matching generated tokens is insufficient to establish numerical correctness.

## Why this points at a readiness bug

The generated reduction waits on an event signaled by the three remote GPUs. Its local contribution is read as well, but the generated graph has no explicit local-producer dependency. Exact data-plus-FIFO reachability confirms that many local producers are not ordered before their reductions, including task 98 → 354. Slowing that producer on a borrowed worker can expose an otherwise hidden assumption about timing.

The source graph already contains this missing ordering guarantee; it is not evidence that the role handoff itself corrupted a task descriptor. The missing dependency is a candidate cause supported by both graph structure and captured data. The next causal test adds only the missing local completion-counter wait, preserving compute and FIFO dispatch. Its A/B experiment is recorded under `../dynamic-local-ready-20261117/`.

## Reproducibility and limits

- `run-stages.sh`: exact GPU commands. `add-stage-capture.py`: diagnostic source modifications; no new block barriers.
- `stage-analysis.json`, `stage-first-differences.csv`, `stage-reduction-inputs.csv`: full results, comparing only graph passes with matching inputs.
- `check-local-reduce-order.py`, `local-reduce-order-summary.json`: graph/FIFO proof for 96 and 100 workers across 17 passes. Missing-path counts are guarantees absent from the graph, not observed-race rates or speedup estimates.
- `analyze-stages.py`: original analysis. `analyze-stages-fast.py`: vectorized checker, verified to reproduce all original summaries, per-rank first differences, input counts and witnesses on all 18 invocations.

First means graph iteration and task order, not a cross-GPU wall-clock timestamp. FIFO’s first trial is a measured reference, not an independent mathematical oracle. Captures alter timing; their latencies must not be reported as benchmark performance. All source edits are confined to frozen diagnostic clones. Full generated kernels and binary snapshots remain at `/pscratch/sd/r/rb895/team24-mpk/runs/dynamic-stage-capture-20261117-11`.

![Observed dependency boundary](first-boundary.png)

`stage-evidence-logs.tar.gz` contains the run logs, per-rank trial records, compiled metadata, exact commands and completed analysis. Large binary snapshots remain on Perlmutter.

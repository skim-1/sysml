# Four-GPU MPK experiment, November 8, 2026

Remote run directory:
`$PSCRATCH/team24-mpk/runs/multigpu-20261108-01`.
Allocation: `61021469`, node `nid001288`, four A100-SXM4-40GB GPUs.

The experiment uses Qwen3-8B, batch 1, three requested generated tokens,
the same short and long prompts as the November 5 study, one warmup, and
five measured repeats per baseline/profiled mode. Each GPU writes separate
trial metrics and assigned-profiler traces. No new scheduling policy is tested.

## Setup and source changes

The original Mirage tree and earlier results are preserved. `source/` is an
isolated copy of the existing modified include, Python, and demo directories,
sharing only the unchanged dependency directory.

* Use MPI to launch four model shards on one node and NVSHMEM over NVLink.
* Use the combined persistent kernel for multiple GPUs. The split launch path
  in this checkout explicitly does not support NVSHMEM.
* Add rank suffixes to trace names and save trial timing/token IDs per rank.
* Add a host MPI barrier before each timed invocation.
* Time worker lifetimes in the combined kernel as well as in the split kernel.
* Allocate scheduler profiler slots for the physical combined-kernel block IDs.
  CSV export subtracts the worker-block offset to produce logical scheduler
  block IDs. Native profiler JSON preserves the physical IDs.
* Increase worker event capacity from 16,384 to 65,536 to avoid losing records
  when communication adds tasks. Existing overflow/unclosed-range checks remain.
* Add event 31 for task types 301/302. Code inspection places put/quiet/remote signal inside task 301.
  Local reduction (task 107) calls quiet and arithmetic within the compute
  timer. Event 31 is not pure wire time or total communication-caused delay.
* Fix invalid small sharded GEMM tiles: for a 1,536-column QKV projection,
  the demo's default of 96 tasks requested unsupported 16-column CUTLASS tiles.
  Use 24 valid 64-column tiles. This is a compatibility correction, not the
  alternative scheduling policy required by the assignment.

The assigned `leepoly/sm-profiler` source remains unchanged.

## Software and comparison limits

The multi-GPU runtime requires NVSHMEM >=3.5.19. The site's available standalone
module was 3.2.5. The isolated experiment therefore uses the NVIDIA CUDA-12
NVSHMEM 3.5.21 package, OpenMPI 5.0.7, CUDA 12.9 and system GCC 13.2.
Remote transport is disabled because all four GPUs are on one NVLink node.
The four-rank MPI and NVSHMEM ring checks passed before the model experiment.

This differs from the older single-GPU CUDA-12.4 build. Do not treat a ratio
against those earlier timings as a controlled GPU scaling result. A matching
single-GPU control was run in `run-one-gpu-control.sh`. One GPU naturally
uses the split launch, while four GPUs use the combined NVSHMEM launch.

The summary script uses per-rank CUDA-event durations and reports their maximum
for each trial. GPU timestamp clocks are not assumed synchronized. Phase spans
and work bounds are rank-local. No validated multi-GPU dependency-chain bound
or causal scheduler-overhead breakdown is claimed by this initial summary.

## Files

* `prepare.py`, `fix-sharded-tiles.py`: create and adapt the isolated source.
* `activate-multigpu.sh`: select the isolated software/runtime paths.
* `nvshmem-smoke.cu`: four-GPU ring communication check.
* `run-on-node.sh`: communication and initial model smoke tests.
* `run-matrix.sh`: four-GPU baseline/profiled workloads and correctness checks.
* `run-one-gpu-control.sh`: same-stack one-GPU comparison.
* `summarize-multigpu.py`: rank-local task count/phase checks and timing summary.

Run status and numerical results are recorded below and in the CSV/JSON files.

## Validated numerical results

* short: one-GPU baseline 98.387 ms; four-GPU baseline 60.810 ms; ratio 1.618.
* long: one-GPU baseline 247.020 ms; four-GPU baseline 155.408 ms; ratio 1.589.

All 50 instrumented traces passed task-count and disjoint-phase checks. All trial/rank output token IDs match across both GPU counts and modes. The raw evidence archive SHA-256 is 712344504f67b4db0273077757aa75773ca070cb4d0f673c99dbae127446f4eb. The GPU allocation was released after packaging. This is analysis of the existing runtime, with compatibility/instrumentation changes only. No alternative scheduling policy was implemented or tested.

## Communication comparison and waiting analysis

`analyze-communication.py` scans all 40 four-GPU traces. Task 301 sends and task 107 local reductions match graph counts; every poll is paired with the next task on its worker and total polling reconciles. `communication-analysis.json` and `communication-rank-trials.csv` retain the values.

* Per GPU per graph: 13,824 sends and 4,608 local reductions, versus zero of these tasks on one GPU. A percentage increase from zero is undefined.
* Added send + local-reduction code: 9.770 ms/worker short; 24.988 ms/worker long. Local reduction is already inside the Compute category.
* Total send time grows 2.568x, while graph executions grow 17/7=2.429x. Send time per worker per graph grows 1.072 to 1.134 ms (+5.7%). Send + reduction grows 1.396 to 1.470 ms (+5.3%).
* Polling before ordinary compute accounts for 69.5%/69.9%; directly before local reduction 3.3%/1.7% (short/long). This identifies the waiting consumer, not a causal network delay.
* Send includes put/quiet/remote signaling. Reduction includes quiet and arithmetic. Neither is pure transfer time. Worker-time categories overlap across workers and cannot be added as serial wall-time overhead.
* The raw archive is frozen. See `analysis-corrections.md` for the narrower source-verified interpretation that supersedes its early communication caveat.

Local analysis commands actually executed:
```bash
work/plot-env/bin/python outputs/multigpu-20261108/analyze-communication.py
work/plot-env/bin/python outputs/multigpu-20261108/plot-communication.py
```

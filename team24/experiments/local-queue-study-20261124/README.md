# MPK runtime hill climb: local-queue-study-20261124

Allocation **61927876**, four A100s, node `nid001224`. All 4,408 rank/trial correctness records pass.

**compile-noepoch**: previous-best median **154.436 ms**, candidate **154.211 ms** (0.15% lower median latency). Mean paired benefit **-0.658 ms**, descriptive 95% t interval **[-2.479, 1.164] ms**.

The candidate does not establish an improvement over the previous best under the predeclared positive-interval rule. Retain the previous best.

![Fresh confirmation](fresh-confirmation.png)

## What stayed fixed

Dense Qwen3-8B; tensor parallelism across four A100s; batch 1; 115 formatted prompt tokens; three generated tokens; 17 graph passes. Raw prompt: `"Explain how a GPU executes tasks. " * 12`. Each GPU has 100 worker blocks and eight scheduler blocks. Two alternating receive buffers, the local-reduction guard and 100 LM-head partitions remain fixed. No attention, tensor math, tiles, data graph or FIFO ordering was changed.

## How the comparison works

The previous best is selected using completed earlier experiments. Screening chooses a candidate; its screening timings are excluded from confirmation. Confirmation uses six fresh counterbalanced process pairs, ten warmups and 30 measured invocations per process. Each invocation is summarized by the maximum rank-local CUDA-event duration. Six process pairs are the uncertainty units. This measures the fixed prefill/decode invocation, not one transformer layer.

| Pair | Previous best (ms) | Candidate (ms) | Benefit (ms) |
|---:|---:|---:|---:|
| 1 | 154.459 | 154.841 | -0.382 |
| 2 | 154.440 | 153.881 | 0.559 |
| 3 | 153.256 | 157.328 | -4.071 |
| 4 | 154.457 | 154.541 | -0.084 |
| 5 | 154.433 | 153.861 | 0.572 |
| 6 | 153.155 | 153.695 | -0.540 |

The median is slightly lower while the mean paired benefit is negative. Both summaries retain every process: one candidate process is slower than the others. No observation was discarded. The uncertainty interval spans zero, so the small median difference is not a confirmed win.


## Controls and screening

| Case | Screening process median (ms) |
|---|---:|
| compile-coldtail | 153.128 |
| compile-control | 154.475 |
| compile-noepoch | 153.660 |
| compile-parent | 153.450 |
| compile-reference | 155.711 |
| compile-single | 153.245 |
| compile-singlefifo | 156.881 |
| mechanism-1-control | 154.371 |
| mechanism-2-single | 153.302 |
| mechanism-3-noepoch | 153.630 |
| mechanism-4-coldtail | 154.613 |
| mechanism-5-coldtail | 153.323 |
| mechanism-6-noepoch | 153.637 |
| mechanism-7-single | 154.557 |
| mechanism-8-control | 153.185 |

These screen/process values are descriptive and were used for candidate selection. They do not establish an independent speedup for every control. Source and compiled-configuration witnesses distinguish the controls from accidentally reusing a cached library.

## Runtime mechanisms tested

Parent: `/pscratch/sd/r/rb895/team24-mpk/runs/fifo-identity-20261123-26/compile-split/compiled` (prefetch cap 16, static entry 0).

- **Single local task queue:** skip probing the unused second queue. This is guarded to offline execution with zero remote schedulers and the verified event types. Remote tensor signals and data waits remain enabled.
- **Unused epoch work:** skip epoch-endpoint reset/publication when zero scheduler blocks can borrow work. Allocations and cursor/stat resets remain.
- **Cold fields at the end:** move dormant dynamic-role fields to the end of `RuntimeConfig`, preserving values and operations while restoring the common hot pointer offsets to the original FIFO layout.
- **Single-queue original FIFO:** test the queue specialization independently of the zero-lending implementation.

Actual compiled flags and layout offsets are saved in `runtime-config-validation.json`. Static stack size or instruction count alone does not measure executed spill traffic or prove why a variant wins.

| Compiled case | Config size, task/event/queue pointer offsets (bytes) |
|---|---|
| compile-coldtail | [392, 88, 104, 112] |
| compile-control | [392, 88, 136, 144] |
| compile-noepoch | [392, 88, 136, 144] |
| compile-single | [392, 88, 136, 144] |
| compile-singlefifo | [360, 88, 104, 112] |

## Assigned SM profiler

One separate fully instrumented invocation per arm follows ten warmups. Profile allocation: 61927876, node nid001224. Each case uses the unchanged assigned `leepoly/sm-profiler`. Full tracing perturbs runtime; these values must not be subtracted from the bare latency.

| Instrumented arm | Compute | Communication | Poll | Barrier | Queue/load | Signaling | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous best | 56.744 | 18.518 | 92.670 | 1.497 | 1.647 | 4.451 | 12.454 |
| compile-noepoch | 56.637 | 18.192 | 94.575 | 1.491 | 1.651 | 4.472 | 12.572 |

Values are recorded ms per worker, averaged over four ranks. Polling includes necessary producer waits as well as detection delay. Concurrent waits are not additive serial savings. Green task timing does not mean every arithmetic unit is busy.

![Assigned profiler phase accounting](worker-phase-accounting.png)

![Assigned-profiler worker timelines](worker-timelines.png)

Each row is one worker block. Timelines sample at 50 µs using each rank’s own first actor as its origin; GPU clocks are not cross-aligned. Short events can disappear in this view. Exact raw CSV files and tensor snapshots remain in the remote run directories identified in the provenance manifest.

## Work-conserving lower bound and gap

For one GPU, T_work = sum of measured compute/communication task durations divided by 100 workers. This relaxes dependencies and dispatch costs. The actor-span minus T_work gap therefore contains necessary dependency stalls as well as runtime effects; it is not a pure scheduler-overhead measurement.

| Instrumented arm | Mean rank actor span (ms) | Mean rank work/P (ms) | Mean rank gap (ms) |
|---|---:|---:|---:|
| profile-reference | 187.982 | 75.262 | 112.720 |
| profile-candidate | 189.589 | 74.828 | 114.760 |

Each value averages the four independently measured rank-local quantities. The critical-chain bounds below use the dependency graph across ranks and measured task durations, without aligning GPU clock origins.

| Instrumented arm | Data-chain bound | Data + FIFO-chain bound | Maximum rank actor span |
|---|---:|---:|---:|
| profile-candidate | 141.545 | 152.001 | 189.594 |
| profile-reference | 141.039 | 150.987 | 187.985 |

Bounds use each capture’s own measured task durations and relax dispatch, signaling and transport costs. A lower measured-duration bound with the same graph is not a shorter dependency structure or a promised speedup.

All four assigned-profiler rank captures reproduce the same task graph and worker assignment over all 17 passes.

## Validation and limits

4,408 rank/trial records pass token, counter, partial-argmax, attention/MLP reduction and selected active-row tensor agreement with the tested FIFO reference. Exact task-graph and compiled configuration checks pass. All zero-lending role counters remain zero. This is agreement with FIFO, not an independent full-model reference proof.

One model, batch and prompt are tested. Each bare confirmation uses one allocation; SM captures may use a separate allocation, identified above. A positive result should be confirmed on another allocation and workload. A negative result rules out this tested implementation/configuration, not every possible scheduling design. Both the parent and these controls retain FIFO task ordering; no dynamic reassignment or work stealing is being claimed.

## Reproduction and evidence

The per-study commands are saved in `executed-driver.sh`. Additional drivers and restarts are identified in `execution-context.json` and documented below. `run-followup.sh` in the runtime-mechanism cohort records the final allocation and runs its SM-profile pair followed by the queue/epoch/layout study. `case-config.json` and `run.log` in each remote case record the actual settings and output. `execution-context.json` identifies the allocation. `source-sha256.json` and `executed-source-overlay.tar.gz` identify the executed source, libraries, assigned profiler and raw traces.


Machine-readable results: `fresh-pairs.csv`, `screening-latency.csv`, `holdout-summary.json`, `correctness-analysis.json`, `runtime-config-validation.json` and, where collected, `nsight-invocations.csv` and `profile-accounting.json`.


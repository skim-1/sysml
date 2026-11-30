# MPK runtime hill climb: ring-index-20261124

Allocation **61946119**, four A100s, node `nid002857`. All 4,248 rank/trial correctness records pass.

**compile-both**: previous-best median **154.446 ms**, candidate **153.355 ms** (0.71% lower median latency). Mean paired benefit **-0.129 ms**, descriptive 95% t interval **[-2.477, 2.219] ms**.

The candidate does not establish an improvement over the previous best under the predeclared positive-interval rule. Retain the previous best.

![Fresh confirmation](fresh-confirmation.png)

## What stayed fixed

Dense Qwen3-8B; tensor parallelism across four A100s; batch 1; 115 formatted prompt tokens; three generated tokens; 17 graph passes. Raw prompt: `"Explain how a GPU executes tasks. " * 12`. Each GPU has 100 worker blocks and eight scheduler blocks. Two alternating receive buffers, the local-reduction guard and 100 LM-head partitions remain fixed. No attention, tensor math, tiles, data graph or FIFO ordering was changed.

## How the comparison works

The previous best is selected using completed earlier experiments. Screening chooses a candidate; its screening timings are excluded from confirmation. Confirmation uses six fresh counterbalanced process pairs, ten warmups and 30 measured invocations per process. Each invocation is summarized by the maximum rank-local CUDA-event duration. Six process pairs are the uncertainty units. This measures the fixed prefill/decode invocation, not one transformer layer.

| Pair | Previous best (ms) | Candidate (ms) | Benefit (ms) |
|---:|---:|---:|---:|
| 1 | 154.385 | 153.383 | 1.002 |
| 2 | 153.589 | 153.101 | 0.488 |
| 3 | 154.676 | 159.251 | -4.574 |
| 4 | 153.235 | 153.327 | -0.092 |
| 5 | 154.507 | 153.481 | 1.026 |
| 6 | 154.611 | 153.233 | 1.378 |

The median is slightly lower while the mean paired benefit is negative. Both summaries retain every process: one candidate process is slower than the others. No observation was discarded. The uncertainty interval spans zero, so the small median difference is not a confirmed win.


## Controls and screening

| Case | Screening process median (ms) |
|---|---:|
| compile-both | 153.392 |
| compile-control | 154.461 |
| compile-parent | 153.358 |
| compile-reference | 155.418 |
| compile-sched | 154.502 |
| compile-worker | 154.399 |
| mechanism-1-control | 153.452 |
| mechanism-2-worker | 153.099 |
| mechanism-3-sched | 154.620 |
| mechanism-4-both | 153.257 |
| mechanism-5-both | 154.880 |
| mechanism-6-sched | 153.195 |
| mechanism-7-worker | 159.282 |
| mechanism-8-control | 161.478 |

These screen/process values are descriptive and were used for candidate selection. They do not establish an independent speedup for every control. Source and compiled-configuration witnesses distinguish the controls from accidentally reusing a cached library.

## Power-of-two queue indexing

Worker task queues have capacity 8,192 and scheduler event queues have capacity 4,096. Both are powers of two. The prototype uses `position & (capacity - 1)` for selected queue indices in place of the runtime 64-bit remainder. Worker-only, scheduler-only and both-queue variants were screened. Queue sizes, cursors, allocation layout, FIFO order, dependencies and model computation remain unchanged.

The host rejects unsupported capacities. CPU checks execute the shared C++ helper over 1,250,035 64-bit cases, including boundaries and wraparound; CUDA and GPU tests provide separate evidence. The actual compiled mask is checked in every trial.

A separate compile-only PTX audit counts 37 `rem.u64` instructions in the rebuilt control persistent entry and 15 in the both-queue variant. This confirms an instruction-level change, not the number of executed divisions or a measured time saving. See `ptx-audit.json` and the remote retained PTX and compile commands.

## Assigned SM profiler

One separate fully instrumented invocation per arm follows ten warmups. Profile allocation: 61946119, node nid002857. Each case uses the unchanged assigned `leepoly/sm-profiler`. Full tracing perturbs runtime; these values must not be subtracted from the bare latency.

| Instrumented arm | Compute | Communication | Poll | Barrier | Queue/load | Signaling | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous best | 56.587 | 18.388 | 93.780 | 1.496 | 1.650 | 4.454 | 12.416 |
| compile-both | 56.939 | 18.181 | 93.833 | 1.491 | 1.586 | 4.493 | 12.506 |

Values are recorded ms per worker, averaged over four ranks. Polling includes necessary producer waits as well as detection delay. Concurrent waits are not additive serial savings. Green task timing does not mean every arithmetic unit is busy.

![Assigned profiler phase accounting](worker-phase-accounting.png)

![Assigned-profiler worker timelines](worker-timelines.png)

Each row is one worker block. Timelines sample at 50 µs using each rank’s own first actor as its origin; GPU clocks are not cross-aligned. Short events can disappear in this view. Exact raw CSV files and tensor snapshots remain in the remote run directories identified in the provenance manifest.

## Work-conserving lower bound and gap

For one GPU, T_work = sum of measured compute/communication task durations divided by 100 workers. This relaxes dependencies and dispatch costs. The actor-span minus T_work gap therefore contains necessary dependency stalls as well as runtime effects; it is not a pure scheduler-overhead measurement.

| Instrumented arm | Mean rank actor span (ms) | Mean rank work/P (ms) | Mean rank gap (ms) |
|---|---:|---:|---:|
| profile-reference | 188.770 | 74.975 | 113.795 |
| profile-candidate | 189.029 | 75.120 | 113.909 |

Each value averages the four independently measured rank-local quantities. The critical-chain bounds below use the dependency graph across ranks and measured task durations, without aligning GPU clock origins.

## Scheduler dispatch ranges

The assigned profiler records 13.947 ms per scheduler warp in the parent handler/dispatch ranges and 11.701 ms in the candidate, averaged across four ranks. These ranges include control handling and overlap compute, communication and other schedulers. Their difference is not an additive latency saving. Event fetch and publication stay in the handler/dispatch category; queue polling is measured separately.

![Scheduler dispatch and worker queue ranges](scheduler-dispatch.png)

| Instrumented arm | Data-chain bound | Data + FIFO-chain bound | Maximum rank actor span |
|---|---:|---:|---:|
| profile-candidate | 141.927 | 151.379 | 189.038 |
| profile-reference | 140.737 | 151.027 | 188.782 |

Bounds use each capture’s own measured task durations and relax dispatch, signaling and transport costs. A lower measured-duration bound with the same graph is not a shorter dependency structure or a promised speedup.

All four assigned-profiler rank captures reconstruct the same FIFO worker assignment over all 17 passes. Reconstruction is checked against recorded task types/counts; the CPU mapping checks and numerical checks provide separate evidence.

## Validation and limits

4,248 rank/trial records pass token, counter, partial-argmax, attention/MLP reduction and selected active-row tensor agreement with the tested FIFO reference. Exact task-graph and compiled configuration checks pass. All zero-lending role counters remain zero. This is agreement with FIFO, not an independent full-model reference proof.

One model, batch and prompt are tested. Each bare confirmation uses one allocation; SM captures may use a separate allocation, identified above. A positive result should be confirmed on another allocation and workload. A negative result rules out this tested implementation/configuration, not every possible scheduling design. Both the parent and these controls retain FIFO task ordering; no dynamic reassignment or work stealing is being claimed.

## Reproduction and evidence

The per-study commands are saved in `executed-driver.sh`. Additional drivers and restarts are identified in `execution-context.json` and documented below. `run-allocation.sh` records the GPU allocation and runs the study as its main command. `case-config.json` and `run.log` in each remote case record the actual settings and output. `execution-context.json` identifies the allocation. `source-sha256.json` and `executed-source-overlay.tar.gz` identify the executed source, libraries, assigned profiler and raw traces.


Machine-readable results: `fresh-pairs.csv`, `screening-latency.csv`, `holdout-summary.json`, `correctness-analysis.json`, `runtime-config-validation.json` and, where collected, `nsight-invocations.csv` and `profile-accounting.json`.


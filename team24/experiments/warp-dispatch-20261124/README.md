# MPK runtime hill climb: warp-dispatch-20261124

Allocation **61942671**, four A100s, node `nid001513`. All 4,248 rank/trial correctness records pass.

**compile-warp32**: previous-best median **153.826 ms**, candidate **154.134 ms** (0.20% higher median latency). Mean paired benefit **-0.404 ms**, descriptive 95% t interval **[-1.198, 0.390] ms**.

The candidate does not establish an improvement over the previous best under the predeclared positive-interval rule. Retain the previous best.

![Fresh confirmation](fresh-confirmation.png)

## What stayed fixed

Dense Qwen3-8B; tensor parallelism across four A100s; batch 1; 115 formatted prompt tokens; three generated tokens; 17 graph passes. Raw prompt: `"Explain how a GPU executes tasks. " * 12`. Each GPU has 100 worker blocks and eight scheduler blocks. Two alternating receive buffers, the local-reduction guard and 100 LM-head partitions remain fixed. No attention, tensor math, tiles, data graph or FIFO ordering was changed.

## How the comparison works

The previous best is selected using completed earlier experiments. Screening chooses a candidate; its screening timings are excluded from confirmation. Confirmation uses six fresh counterbalanced process pairs, ten warmups and 30 measured invocations per process. Each invocation is summarized by the maximum rank-local CUDA-event duration. Six process pairs are the uncertainty units. This measures the fixed prefill/decode invocation, not one transformer layer.

| Pair | Previous best (ms) | Candidate (ms) | Benefit (ms) |
|---:|---:|---:|---:|
| 1 | 154.375 | 154.695 | -0.320 |
| 2 | 154.326 | 153.561 | 0.765 |
| 3 | 153.326 | 153.541 | -0.215 |
| 4 | 153.129 | 154.710 | -1.580 |
| 5 | 153.164 | 153.573 | -0.409 |
| 6 | 154.342 | 155.009 | -0.668 |

## Controls and screening

| Case | Screening process median (ms) |
|---|---:|
| compile-control | 153.608 |
| compile-parent | 153.474 |
| compile-reference | 155.688 |
| compile-serial32 | 155.144 |
| compile-warp128 | 154.729 |
| compile-warp32 | 154.635 |
| mechanism-1-control | 153.467 |
| mechanism-2-warp32 | 153.634 |
| mechanism-3-serial32 | 159.725 |
| mechanism-4-warp128 | 154.973 |
| mechanism-5-warp128 | 154.798 |
| mechanism-6-serial32 | 155.820 |
| mechanism-7-warp32 | 153.467 |
| mechanism-8-control | 153.287 |

These screen/process values are descriptive and were used for candidate selection. They do not establish an independent speedup for every control. Source and compiled-configuration witnesses distinguish the controls from accidentally reusing a cached library.

## Cooperative scheduler dispatch

The original scheduler uses lane zero of each warp to fill its worker queues. The prototype uses all 32 lanes to write a bounded batch of task IDs in parallel, then publishes initialized queue prefixes. The task-to-worker mapping, queue slots and FIFO order match the original nested loops. Task dependencies, attention and GEMM implementations remain unchanged.

- **warp32:** up to 32 task IDs per publication batch, 32 writer lanes.
- **warp128:** up to 128 task IDs per publication batch, 32 writer lanes.
- **serial32:** the same 32-task batching protocol, with lane zero writing all IDs; this helps separate batching from parallel writing.

Writing lanes fence their global stores, all lanes synchronize, and lane zero publishes release-ordered queue tails. Workers retain acquire loads and all original dependency waits. This follows the ordering requirements in the [CUDA programming guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#synchronization-functions). CPU checks execute the shared C++ mapping helpers and verify 3,138,071 queue entries over 36,288 scenarios, including partial batches and ring wraparound; GPU numerical and ownership checks provide separate evidence.

The implementation is guarded to offline multi-GPU FIFO, one request, no remote schedulers or borrowers, and the supported event types. Unsupported combinations and mismatched cached kernels are rejected. The compiled batch/writer tuple is checked in every trial. The prototype also specializes event handling, so a win over the parent alone would not isolate every mechanism.

## Assigned SM profiler

One separate fully instrumented invocation per arm follows ten warmups. Profile allocation: 61942671, node nid001513. Each case uses the unchanged assigned `leepoly/sm-profiler`. Full tracing perturbs runtime; these values must not be subtracted from the bare latency.

| Instrumented arm | Compute | Communication | Poll | Barrier | Queue/load | Signaling | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous best | 56.616 | 18.215 | 92.998 | 1.496 | 1.661 | 4.454 | 12.527 |
| compile-warp32 | 56.816 | 18.185 | 92.778 | 1.492 | 1.680 | 4.467 | 12.498 |

Values are recorded ms per worker, averaged over four ranks. Polling includes necessary producer waits as well as detection delay. Concurrent waits are not additive serial savings. Green task timing does not mean every arithmetic unit is busy.

![Assigned profiler phase accounting](worker-phase-accounting.png)

![Assigned-profiler worker timelines](worker-timelines.png)

Each row is one worker block. Timelines sample at 50 µs using each rank’s own first actor as its origin; GPU clocks are not cross-aligned. Short events can disappear in this view. Exact raw CSV files and tensor snapshots remain in the remote run directories identified in the provenance manifest.

## Work-conserving lower bound and gap

For one GPU, T_work = sum of measured compute/communication task durations divided by 100 workers. This relaxes dependencies and dispatch costs. The actor-span minus T_work gap therefore contains necessary dependency stalls as well as runtime effects; it is not a pure scheduler-overhead measurement.

| Instrumented arm | Mean rank actor span (ms) | Mean rank work/P (ms) | Mean rank gap (ms) |
|---|---:|---:|---:|
| profile-reference | 187.968 | 74.832 | 113.137 |
| profile-candidate | 187.915 | 75.001 | 112.914 |

Each value averages the four independently measured rank-local quantities. The critical-chain bounds below use the dependency graph across ranks and measured task durations, without aligning GPU clock origins.

## Scheduler dispatch ranges

The assigned profiler records 13.742 ms per scheduler warp in the parent handler/dispatch ranges and 1.933 ms in the candidate, averaged across four ranks. These ranges include control handling and overlap compute, communication and other schedulers. Their difference is not an additive latency saving. Event fetch and publication stay in the handler/dispatch category; queue polling is measured separately.

![Scheduler dispatch and worker queue ranges](scheduler-dispatch.png)

| Instrumented arm | Data-chain bound | Data + FIFO-chain bound | Maximum rank actor span |
|---|---:|---:|---:|
| profile-candidate | 140.980 | 150.335 | 187.923 |
| profile-reference | 140.523 | 150.202 | 187.983 |

Bounds use each capture’s own measured task durations and relax dispatch, signaling and transport costs. A lower measured-duration bound with the same graph is not a shorter dependency structure or a promised speedup.

All four assigned-profiler rank captures reconstruct the same FIFO worker assignment over all 17 passes. Reconstruction is checked against recorded task types/counts; the CPU mapping checks and numerical checks provide separate evidence.

## Another target checked: completion counters

A read-only diagnostic of the earlier reference trace groups signaling by event fan-in. Median recorded signaling ranges are 1.504 microseconds for single-producer events and 1.120 microseconds for events with at least 32 producers. The task mixes differ, and a signaling range includes bookkeeping and profiling. This does not prove atomic contention absent, but it does not support prioritizing a high-fan-in counter hierarchy. See `fanin-analysis.json` for all buckets and caveats.

## Validation and limits

4,248 rank/trial records pass token, counter, partial-argmax, attention/MLP reduction and selected active-row tensor agreement with the tested FIFO reference. Exact task-graph and compiled configuration checks pass. All zero-lending role counters remain zero. This is agreement with FIFO, not an independent full-model reference proof.

One model, batch and prompt are tested. Each bare confirmation uses one allocation; SM captures may use a separate allocation, identified above. A positive result should be confirmed on another allocation and workload. A negative result rules out this tested implementation/configuration, not every possible scheduling design. Both the parent and these controls retain FIFO task ordering; no dynamic reassignment or work stealing is being claimed.

## Reproduction and evidence

The per-study commands are saved in `executed-driver.sh`. Additional drivers and restarts are identified in `execution-context.json` and documented below. `run-allocation.sh` records the GPU allocation and runs the study as its main command. `case-config.json` and `run.log` in each remote case record the actual settings and output. `execution-context.json` identifies the allocation. `source-sha256.json` and `executed-source-overlay.tar.gz` identify the executed source, libraries, assigned profiler and raw traces.


Machine-readable results: `fresh-pairs.csv`, `screening-latency.csv`, `holdout-summary.json`, `correctness-analysis.json`, `runtime-config-validation.json` and, where collected, `nsight-invocations.csv` and `profile-accounting.json`.


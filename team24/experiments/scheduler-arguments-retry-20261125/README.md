# Scheduler configuration at an outlined function boundary

The selected candidate regresses; keep the incumbent.

Allocation **61994097**, node `nid001064`, four A100s; **5,688 numerical/config rank-trial checks passed**. Selected `compile-gridreference` mode3.

Incumbent median **153.536 ms**; candidate median **154.536 ms**. Mean paired benefit **-1.271 ms**, descriptive 95% t interval **[-1.945,-0.596] ms**. Positive means faster.

![Fresh confirmation](fresh-confirmation.png)

## Hypothesis and changes

Study42 did not improve latency by outlining the scheduler. Its generated scheduler code contains local loads at configuration argument offsets. This follow-up tests references across that actual device-function boundary, with and without CUDA grid-constant parameter storage. The preflight audit includes both the main entry and outlined scheduler functions, because inspecting only the caller can miss changes in the callee. The by-value case is retained as a compile diagnostic, not a newly screened GPU candidate. Plain-reference and grid-reference variants are distinct generated code and both are tested. Static local-load counts are not executed instruction counts, do not establish a hardware bottleneck and do not predict a speedup. Actual compiled witnesses report the selected mode and RuntimeConfig size; size must agree among variants within a profiling scope. NVIDIA documents [grid-constant parameters](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#grid-constant), which can avoid a per-thread copy when a parameter address is taken. FIFO assignment, dependency ordering, memory scopes, buffers, allocation sizes, graph, tensor math and task tiles are unchanged.

| Mode | Change |
|---:|---|
| 0 | Original forced-inline scheduler, RuntimeConfig by value. |
| 1 | Outlined scheduler with RuntimeConfig by value; CPU-only diagnostic already GPU-tested in study42. |
| 2 | Outlined scheduler receives RuntimeConfig const&; main kernel parameter remains by value. |
| 3 | Outlined scheduler receives RuntimeConfig const&; main kernel parameter is const __grid_constant__. |

## Workload and method

Dense Qwen3-8B, tensor parallelism across four A100s, batch 1. Raw prompt: `"Explain how a GPU executes tasks. " * 12`;115 formatted prompt tokens;3 generated tokens;17 graph passes. Each GPU uses 100 workers,8 scheduler CTAs,100 LM-head partitions,2 communication buffers and the local-reduction readiness guard. Tensor math, task tile shapes, FIFO order, worker assignments and allocation sizes are unchanged.

Each bare process has 10 warmups and 30 measured invocations. Per invocation we take the maximum rank-local CUDA-event duration, then its process median. Three separate screening processes per eligible variant select the lowest mean process median. Screening data are excluded from 12 fresh counterbalanced process pairs. Pairs are the uncertainty units. All valid observations are retained. This measures a full fixed prefill/decode invocation, not a single layer.

## Screening

| Process | Median invocation (ms) |
|---|---:|
| compile-argreference | 155.740 |
| compile-control | 154.503 |
| compile-gridreference | 155.727 |
| compile-parent | 153.526 |
| compile-reference | 155.352 |
| mechanism-1-control | 154.466 |
| mechanism-2-argreference | 158.057 |
| mechanism-3-gridreference | 154.270 |
| mechanism-4-gridreference | 154.251 |
| mechanism-5-argreference | 156.722 |
| mechanism-6-control | 154.674 |

## Assigned SM-profiler measurements

One separate instrumented capture per arm follows 10 warmups. The profiler is unchanged. Values are aggregate recorded milliseconds divided by 100 workers, averaged over four ranks. These concurrent categories are not serial recoverable latency.

| Arm | Compute | Comm | Poll | Barrier | Queue/load | Signaling issue | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| profile-reference | 56.599 | 18.067 | 92.525 | 1.497 | 1.660 | 4.469 | 12.517 |
| profile-candidate | 56.745 | 18.289 | 93.387 | 1.492 | 1.771 | 4.470 | 12.392 |

In these separate captures, signaling-issue ranges average 4.469 ms per worker for the incumbent and 4.470 ms for the candidate. Queue/load averages 1.660 versus 1.771 ms, while dependency polling averages 92.525 versus 93.387 ms. A shorter signaling-issue range does not establish an end-to-end gain: phases overlap across workers, and these are single instrumented captures. They do not isolate a hardware cause.

![Worker phases](worker-phase-accounting.png)

![Worker timelines](worker-timelines.png)

Each timeline uses its rank’s own first actor; GPU clocks are not aligned. Green is inside the task timer, not proof of full arithmetic utilization. Poll time mixes necessary producer waits with detection/runtime effects. Signaling issue-end is not used as a visibility bound. Full instrumentation changes runtime and cannot explain a bare-latency difference by direct subtraction.

| Arm | Mean actor span | Mean work/P | Mean gap |
|---|---:|---:|---:|
| profile-reference | 187.334 | 74.665 | 112.669 |
| profile-candidate | 188.545 | 75.034 | 113.511 |

Work/P holds measured compute and communication durations fixed and divides their sum by 100. The gap includes dependencies and runtime/profiler effects; it is not pure scheduler overhead.

| Arm | Data-chain bound | Data + FIFO-chain bound | Maximum actor span |
|---|---:|---:|---:|
| profile-candidate | 141.376 | 150.961 | 188.551 |
| profile-reference | 140.408 | 149.915 | 187.337 |

The chain bounds use that capture’s own measured compute durations, with signaling, transport and dispatch relaxed to zero. They are not predictions of bare latency.

## Validation and limits

Generated tokens, event counters, partial argmax, attention/MLP reductions and selected active-row tensors match the tested FIFO reference. Actual compiled-mode witnesses are checked every trial. Exact graphs and 17-pass FIFO worker assignments match. This is agreement on one fixed workload, not an independent full-model proof or general speedup.

Assigned `leepoly/sm-profiler` revision: `71fb1c1629ded75ada34422951f264aa2f3a0832`, unchanged. Source and executed driver hashes are frozen in `source-sha256.json`; source is retained in `executed-source-overlay.tar.gz`. `code-changes.patch` shows the changes. `executed-driver.sh`, each case configuration and run.log record exact commands. Large raw SM traces and tensor snapshots remain on Perlmutter; the ZIP contains compact evidence.

Remote directory: `/pscratch/sd/r/rb895/team24-mpk/runs/scheduler-arguments-retry-20261125-52`.

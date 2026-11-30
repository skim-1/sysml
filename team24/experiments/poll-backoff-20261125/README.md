# Failed dependency-poll backoff

No reliable improvement established; keep the incumbent.

Allocation **61988593**, node `nid001816`, four A100s; **6,648 numerical/config rank-trial checks passed**. Selected `compile-spin` mode1.

Incumbent median **154.339 ms**; candidate median **154.208 ms**. Mean paired benefit **-0.121 ms**, descriptive 95% t interval **[-0.686,+0.444] ms**. Positive means faster.

![Fresh confirmation](fresh-confirmation.png)

## Hypothesis and changes

Workers repeatedly check unfinished producers. This experiment varies only the cadence of failed ordinary local dependency checks to test a tradeoff between detection delay and polling interference. Existing traces show long local waits but do not establish counter contention or avoidable latency. All acquire loads and their scopes, the local-reduction guard, remote NVSHMEM waits, CTA barriers and original successful-read sleep are preserved. Tensor computation, layouts, buffers and FIFO assignment are unchanged. Delay values are requests to [CUDA nanosleep](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#nanosleep-function), not exact observed delays or a bound on task-start latency. The same pure helper is tested on CPU for progression, reset and saturation; GPU numerical validation remains necessary.

| Mode | Change |
|---:|---|
| 0 | Original requested 10 ns sleep after each ordinary local dependency read, including success. |
| 1 | No sleep after a failed read; original successful-read 10 ns sleep retained. |
| 2 | Requested 50 ns after failed reads; original successful sleep retained. |
| 3 | Requested 200 ns after failed reads; original successful sleep retained. |
| 4 | Stagnant reads double the requested delay from 10 to 200 ns; counter progress resets it to 10 ns. Original successful sleep retained. |

## Workload and method

Dense Qwen3-8B, tensor parallelism across four A100s, batch 1. Raw prompt: `"Explain how a GPU executes tasks. " * 12`;115 formatted prompt tokens;3 generated tokens;17 graph passes. Each GPU uses 100 workers,8 scheduler CTAs,100 LM-head partitions,2 communication buffers and the local-reduction readiness guard. Tensor math, task tile shapes, FIFO order, worker assignments and allocation sizes are unchanged.

Each bare process has 10 warmups and 30 measured invocations. Per invocation we take the maximum rank-local CUDA-event duration, then its process median. Three separate screening processes per eligible variant select the lowest mean process median. Screening data are excluded from 12 fresh counterbalanced process pairs. Pairs are the uncertainty units. All valid observations are retained. This measures a full fixed prefill/decode invocation, not a single layer.

## Screening

| Process | Median invocation (ms) |
|---|---:|
| compile-adaptive | 156.073 |
| compile-control | 154.524 |
| compile-fixed200 | 154.278 |
| compile-fixed50 | 154.029 |
| compile-parent | 164.106 |
| compile-reference | 155.249 |
| compile-spin | 153.317 |
| mechanism-1-control | 153.500 |
| mechanism-10-control | 153.190 |
| mechanism-2-spin | 154.670 |
| mechanism-3-fixed50 | 154.031 |
| mechanism-4-fixed200 | 154.556 |
| mechanism-5-adaptive | 156.042 |
| mechanism-6-adaptive | 154.789 |
| mechanism-7-fixed200 | 155.587 |
| mechanism-8-fixed50 | 155.450 |
| mechanism-9-spin | 154.723 |

## Assigned SM-profiler measurements

One separate instrumented capture per arm follows 10 warmups. The profiler is unchanged. Values are aggregate recorded milliseconds divided by 100 workers, averaged over four ranks. These concurrent categories are not serial recoverable latency.

| Arm | Compute | Comm | Poll | Barrier | Queue/load | Signaling issue | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| profile-reference | 56.684 | 18.547 | 93.763 | 1.496 | 1.646 | 4.458 | 12.499 |
| profile-candidate | 56.605 | 17.994 | 93.072 | 1.492 | 1.670 | 4.469 | 12.505 |

In these separate captures, signaling-issue ranges average 4.458 ms per worker for the incumbent and 4.469 ms for the candidate. Queue/load averages 1.646 versus 1.670 ms, while dependency polling averages 93.763 versus 93.072 ms. A shorter signaling-issue range does not establish an end-to-end gain: phases overlap across workers, and these are single instrumented captures. They do not isolate a hardware cause.

![Worker phases](worker-phase-accounting.png)

![Worker timelines](worker-timelines.png)

Each timeline uses its rank’s own first actor; GPU clocks are not aligned. Green is inside the task timer, not proof of full arithmetic utilization. Poll time mixes necessary producer waits with detection/runtime effects. Signaling issue-end is not used as a visibility bound. Full instrumentation changes runtime and cannot explain a bare-latency difference by direct subtraction.

| Arm | Mean actor span | Mean work/P | Mean gap |
|---|---:|---:|---:|
| profile-reference | 189.093 | 75.231 | 113.862 |
| profile-candidate | 187.807 | 74.599 | 113.208 |

Work/P holds measured compute and communication durations fixed and divides their sum by 100. The gap includes dependencies and runtime/profiler effects; it is not pure scheduler overhead.

| Arm | Data-chain bound | Data + FIFO-chain bound | Maximum actor span |
|---|---:|---:|---:|
| profile-candidate | 140.526 | 149.972 | 187.820 |
| profile-reference | 141.248 | 151.574 | 189.099 |

The chain bounds use that capture’s own measured compute durations, with signaling, transport and dispatch relaxed to zero. They are not predictions of bare latency.

## Validation and limits

Generated tokens, event counters, partial argmax, attention/MLP reductions and selected active-row tensors match the tested FIFO reference. Actual compiled-mode witnesses are checked every trial. Exact graphs and 17-pass FIFO worker assignments match. This is agreement on one fixed workload, not an independent full-model proof or general speedup.

Assigned `leepoly/sm-profiler` revision: `71fb1c1629ded75ada34422951f264aa2f3a0832`, unchanged. Source and executed driver hashes are frozen in `source-sha256.json`; source is retained in `executed-source-overlay.tar.gz`. `code-changes.patch` shows the changes. `executed-driver.sh`, each case configuration and run.log record exact commands. Large raw SM traces and tensor snapshots remain on Perlmutter; the ZIP contains compact evidence.

Remote directory: `/pscratch/sd/r/rb895/team24-mpk/runs/poll-backoff-20261125-46`.

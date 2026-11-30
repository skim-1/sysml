# Physical layout of dependency event counters

No reliable improvement established; keep the incumbent.

Allocation **62008010**, node `nid003988`, four A100s; **6,168 numerical/config rank-trial checks passed**. Selected `compile-pad128` mode3.

Incumbent median **154.087 ms**; candidate median **153.935 ms**. Mean paired benefit **+0.303 ms**, descriptive 95% t interval **[-0.387,+0.993] ms**. Positive means faster.

![Fresh confirmation](fresh-confirmation.png)

## Hypothesis and changes

The earlier argument-passing and direct-stream studies did not produce a reliable gain. This experiment changes the physical placement of readiness counters,keeping the original FIFO ordering and counter protocol. NVIDIA documents [L2 atomic operations and32-byte sectors](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) and discusses [nearby-address atomic contention](https://docs.nvidia.com/nsight-compute/ComputeTriage/). These support a hypothesis,not a measured MPK bottleneck. A read-only audit found temporally overlapping signaling ISSUE ranges for distinct counters sharing sectors;it evaluated allfourpossible8-byte-aligned base offsets. Those ranges do not establish atomic execution/visibility overlap or recoverable wall time. Padding separates distinct counters but cannot remove contention on the same event. Shuffling trades spatial locality for different sharing. Larger footprint and indexing may outweigh any benefit. An8-byte trivially-copyable view maps all existing worker and generated NVSHMEM accesses,without changing121tensor-task source files,event IDs,acquire/release ordering or arithmetic. The RuntimeConfig field changes from a raw pointer to an equally sized/aligned view in mapped modes;compiled configuration sizes are checked within each profiling scope. Counter capacity changes;no tensor buffer is added. CPUtests verify address uniqueness/bounds,integer and size_t indexing,raw copy/layout properties and logical value recovery. Untimed diagnostic snapshots gather physical counters back into logical order for the original counter oracle. CUDA-event invocation timing includes normal counter clearing;diagnostic copies are outside timing.

| Mode | Change |
|---:|---|
| 0 | Original contiguous64-bit counters:90,704bytes for11,338events. |
| 1 | Swap low4-bit nibbles in each256-counter block:92,160bytes. |
| 2 | One counter per32bytes:362,816bytes. |
| 3 | One counter per128bytes:1,451,264bytes. |

## Workload and method

Dense Qwen3-8B, tensor parallelism across four A100s, batch 1. Raw prompt: `"Explain how a GPU executes tasks. " * 12`;115 formatted prompt tokens;3 generated tokens;17 graph passes. Each GPU uses 100 workers,8 scheduler CTAs,100 LM-head partitions,2 communication buffers and the local-reduction readiness guard. Tensor math, task tile shapes, FIFO order and worker assignments are unchanged. Counter-buffer capacity changes as shown in the mode table; tensor-buffer sizes are unchanged.

Each bare process has 10 warmups and 30 measured invocations. Per invocation we take the maximum rank-local CUDA-event duration, then its process median. Three separate screening processes per eligible variant select the lowest mean process median. Screening data are excluded from 12 fresh counterbalanced process pairs. Pairs are the uncertainty units. All valid observations are retained. This measures a full fixed prefill/decode invocation, not a single layer.

## Screening

| Process | Median invocation (ms) |
|---|---:|
| compile-control | 154.098 |
| compile-pad128 | 152.876 |
| compile-pad32 | 154.200 |
| compile-parent | 154.506 |
| compile-reference | 155.240 |
| compile-shuffle | 153.854 |
| mechanism-1-control | 153.589 |
| mechanism-2-shuffle | 153.301 |
| mechanism-3-pad32 | 154.080 |
| mechanism-4-pad128 | 152.623 |
| mechanism-5-pad128 | 154.003 |
| mechanism-6-pad32 | 153.165 |
| mechanism-7-shuffle | 154.661 |
| mechanism-8-control | 153.124 |

## Assigned SM-profiler measurements

One separate instrumented capture per arm follows 10 warmups. The profiler is unchanged. Values are aggregate recorded milliseconds divided by 100 workers, averaged over four ranks. These concurrent categories are not serial recoverable latency.

| Arm | Compute | Comm | Poll | Barrier | Queue/load | Signaling issue | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| profile-reference | 56.597 | 18.373 | 93.602 | 1.496 | 1.663 | 4.461 | 12.486 |
| profile-candidate | 56.647 | 18.372 | 93.627 | 1.491 | 1.647 | 4.571 | 12.493 |

In these separate captures, signaling-issue ranges average 4.461 ms per worker for the incumbent and 4.571 ms for the candidate. Queue/load averages 1.663 versus 1.647 ms, while dependency polling averages 93.602 versus 93.627 ms. A shorter signaling-issue range does not establish an end-to-end gain: phases overlap across workers, and these are single instrumented captures. They do not isolate a hardware cause.

![Worker phases](worker-phase-accounting.png)

![Worker timelines](worker-timelines.png)

Each timeline uses its rank’s own first actor; GPU clocks are not aligned. Green is inside the task timer, not proof of full arithmetic utilization. Poll time mixes necessary producer waits with detection/runtime effects. Signaling issue-end is not used as a visibility bound. Full instrumentation changes runtime and cannot explain a bare-latency difference by direct subtraction.

| Arm | Mean actor span | Mean work/P | Mean gap |
|---|---:|---:|---:|
| profile-reference | 188.679 | 74.970 | 113.709 |
| profile-candidate | 188.848 | 75.019 | 113.829 |

Work/P holds measured compute and communication durations fixed and divides their sum by 100. The gap includes dependencies and runtime/profiler effects; it is not pure scheduler overhead.

| Arm | Data-chain bound | Data + FIFO-chain bound | Maximum actor span |
|---|---:|---:|---:|
| profile-candidate | 141.113 | 151.189 | 188.856 |
| profile-reference | 140.703 | 151.001 | 188.682 |

The chain bounds use that capture’s own measured compute durations, with signaling, transport and dispatch relaxed to zero. They are not predictions of bare latency.

## Validation and limits

Generated tokens, event counters, partial argmax, attention/MLP reductions and selected active-row tensors match the tested FIFO reference. Actual compiled-mode witnesses are checked every trial. Exact graphs and 17-pass FIFO worker assignments match. This is agreement on one fixed workload, not an independent full-model proof or general speedup.

Assigned `leepoly/sm-profiler` revision: `71fb1c1629ded75ada34422951f264aa2f3a0832`, unchanged. Source and executed driver hashes are frozen in `source-sha256.json`; source is retained in `executed-source-overlay.tar.gz`. `code-changes.patch` shows the changes. `executed-driver.sh`, each case configuration and run.log record exact commands. Large raw SM traces and tensor snapshots remain on Perlmutter; the ZIP contains compact evidence.

Remote directory: `/pscratch/sd/r/rb895/team24-mpk/runs/counter-layout-20261125-54`.

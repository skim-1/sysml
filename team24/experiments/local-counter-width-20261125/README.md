# Matching-width local readiness-counter operations

No reliable improvement established; keep the incumbent.

Allocation **62009436**, node `nid003617`, four A100s; **5,208 numerical/config rank-trial checks passed**. Selected `compile-narrow` mode32.

Incumbent median **153.507 ms**; candidate median **154.267 ms**. Mean paired benefit **-0.351 ms**, descriptive 95% t interval **[-1.655,+0.953] ms**. Positive means faster.

![Fresh confirmation](fresh-confirmation.png)

## Hypothesis and changes

The counter-spacing study54 did not establish a reliable improvement. This follow-up changes instruction width while keeping physical counter placement. A graph audit found 6,729 local-writer and 4,608 remote-writer events per rank, with no mixed-writer event. At startup, all four ranks exchange writer classes and validate actual dependency reads and local-reduction guards, using temporary host vectors outside GPU timing. Local fan-in is at most 100. The enforced 119-epoch limit bounds counts by 11,900. Every concurrent local counter read and update changes together. The preparation kernel clears entire 64-bit slots before persistent execution, leaving upper halves zero; diagnostic copies run after execution. Acquire.sys and release.gpu scopes are preserved. Remote NVSHMEM counters and queue cursors remain 64-bit. A graph-admission trap enforces the counter bound. Physical slots, GPU allocation sizes, RuntimeConfig layout, tensor buffers, all 121 tensor-task files, FIFO order and worker assignments are unchanged. CPU boundary, value-recovery, cache and scope checks and both CUDA preflights pass. The default 64-bit preflight stream differs from study34 only in 19 assertion line-number constants, each verified against the same assertion text. The narrow entry has 21,240 static instructions versus 21,288; register/stack/shared resources remain 255/896/2288. These are code-generation checks, not executed-cost or speedup proof. Narrow instructions do not halve memory traffic because slots and cache sectors are unchanged. CUDA [PTX memory-model documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/) supports keeping concurrent synchronization access widths consistent.

| Mode | Change |
|---:|---|
| 64 | Original 64-bit local acquire/release instructions. |
| 32 | 32-bit local acquire.sys loads and release.gpu completion atomics in the low word of original 64-bit slots. Remote NVSHMEM and queue cursors remain 64-bit. |

## Workload and method

Dense Qwen3-8B, tensor parallelism across four A100s, batch 1. Raw prompt: `"Explain how a GPU executes tasks. " * 12`;115 formatted prompt tokens;3 generated tokens;17 graph passes. Each GPU uses 100 workers,8 scheduler CTAs,100 LM-head partitions,2 communication buffers and the local-reduction readiness guard. Tensor math, task tile shapes, FIFO order and worker assignments are unchanged. Physical counter slots, GPU allocation sizes and tensor buffers are unchanged.

Each bare process has 10 warmups and 30 measured invocations. Per invocation we take the maximum rank-local CUDA-event duration, then its process median. Three separate screening processes per eligible variant select the lowest mean process median. Screening data are excluded from 12 fresh counterbalanced process pairs. Pairs are the uncertainty units. All valid observations are retained. This measures a full fixed prefill/decode invocation, not a single layer.

## Screening

| Process | Median invocation (ms) |
|---|---:|
| compile-control | 156.339 |
| compile-narrow | 152.855 |
| compile-parent | 154.653 |
| compile-reference | 155.774 |
| mechanism-1-control | 153.429 |
| mechanism-2-narrow | 152.853 |
| mechanism-3-narrow | 154.241 |
| mechanism-4-control | 162.296 |

## Assigned SM-profiler measurements

One separate instrumented capture per arm follows 10 warmups. The profiler is unchanged. Values are aggregate recorded milliseconds divided by 100 workers, averaged over four ranks. These concurrent categories are not serial recoverable latency.

| Arm | Compute | Comm | Poll | Barrier | Queue/load | Signaling issue | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| profile-reference | 56.674 | 18.261 | 92.663 | 1.497 | 1.642 | 4.455 | 12.486 |
| profile-candidate | 56.794 | 18.896 | 94.861 | 1.490 | 1.642 | 4.021 | 12.459 |

In these separate captures, signaling-issue ranges average 4.455 ms per worker for the incumbent and 4.021 ms for the candidate. Queue/load averages 1.642 versus 1.642 ms, while dependency polling averages 92.663 versus 94.861 ms. A shorter signaling-issue range does not establish an end-to-end gain: phases overlap across workers, and these are single instrumented captures. They do not isolate a hardware cause.

![Worker phases](worker-phase-accounting.png)

![Worker timelines](worker-timelines.png)

Each timeline uses its rank’s own first actor; GPU clocks are not aligned. Green is inside the task timer, not proof of full arithmetic utilization. Poll time mixes necessary producer waits with detection/runtime effects. Signaling issue-end is not used as a visibility bound. Full instrumentation changes runtime and cannot explain a bare-latency difference by direct subtraction.

| Arm | Mean actor span | Mean work/P | Mean gap |
|---|---:|---:|---:|
| profile-reference | 187.678 | 74.935 | 112.743 |
| profile-candidate | 190.164 | 75.691 | 114.473 |

Work/P holds measured compute and communication durations fixed and divides their sum by 100. The gap includes dependencies and runtime/profiler effects; it is not pure scheduler overhead.

| Arm | Data-chain bound | Data + FIFO-chain bound | Maximum actor span |
|---|---:|---:|---:|
| profile-candidate | 141.556 | 152.612 | 190.173 |
| profile-reference | 140.649 | 150.280 | 187.686 |

The chain bounds use that capture’s own measured compute durations, with signaling, transport and dispatch relaxed to zero. They are not predictions of bare latency.

## Scheduler measurements

Each GPU has 8 scheduler blocks with 4 logical scheduler warps each. Values below are milliseconds per scheduler warp, averaged across all four ranks in one separate capture per arm. Queue wait is the scheduler waiting for events. Event handling includes dispatch and the small nested batch-preparation interval. These are concurrent scheduler lifetimes, not serial additions to the worker gap.

| Arm | Lifetime | Queue wait | Event handling | Nested batch preparation |
|---|---:|---:|---:|---:|
| profile-reference | 187.654 | 173.885 | 13.735 | 0.006 |
| profile-candidate | 190.140 | 176.387 | 13.719 | 0.007 |

Scheduler event-handling time is similar in these captures. This does not establish that the baseline scheduler is optimal or that all queue waiting is avoidable.

## Validation and limits

Generated tokens, event counters, partial argmax, attention/MLP reductions and selected active-row tensors match the tested FIFO reference. Actual compiled-mode witnesses are checked every trial. Exact graphs and 17-pass FIFO worker assignments match. This is agreement on one fixed workload, not an independent full-model proof or general speedup.

Assigned `leepoly/sm-profiler` revision: `71fb1c1629ded75ada34422951f264aa2f3a0832`, unchanged. Source and executed driver hashes are frozen in `source-sha256.json`; source is retained in `executed-source-overlay.tar.gz`. `code-changes.patch` shows the changes. `executed-driver.sh`, each case configuration and run.log record exact commands. Large raw SM traces and tensor snapshots remain on Perlmutter; the ZIP contains compact evidence.

Remote directory: `/pscratch/sd/r/rb895/team24-mpk/runs/local-counter-width-20261125-60`.

## Next question from the code

Both the 64-bit control and 32-bit candidate retain CCTL.IVALL in the local acquire polling loops; see local-acquire-sass-context.json and narrow-local-acquire-sass-context.json. The word-width change did not remove that part of synchronization. Static instructions do not establish its runtime cost or explain the negative result by themselves. A follow-up could preserve a first acquire fast path, use relaxed reads only while blocked, then require a successful confirming acquire before the existing CTA barrier and computation. Keep remote waits, counter widths, release updates, buffers and FIFO order unchanged. This is a design to test, not an implemented policy or a claimed speedup.

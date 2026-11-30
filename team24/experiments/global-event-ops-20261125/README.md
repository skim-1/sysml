# Explicit-global local event operations

No reliable improvement established; keep the incumbent.

Allocation **61983890**, node `nid001048`, four A100s; **6,168 numerical/config rank-trial checks passed**. Selected `compile-atomic` mode1.

Incumbent median **154.606 ms**; candidate median **153.739 ms**. Mean paired benefit **+0.272 ms**, descriptive 95% t interval **[-0.166,+0.710] ms**. Positive means faster.

![Fresh confirmation](fresh-confirmation.png)

## Hypothesis and changes

Local event counters are device-global allocations, but the original atomic instructions accept generic addresses. We tested explicit global addressing to avoid address-space handling. The host verifies a device allocation and 8-byte alignment; generic pointers are converted to global addresses. Atomic return values and release.gpu/acquire.sys ordering are preserved. NVSHMEM signal/wait operations remain unchanged. Static instruction differences establish code generation changes, not an execution-time gain.

| Mode | Change |
|---:|---|
| 0 | Original generic address-space operations. |
| 1 | Use atom.global.release.gpu.add.u64 for local completion increments. |
| 2 | Use ld.acquire.sys.global.u64 for local dependency and local-reduction guard loads. |
| 3 | Both changes. |

## Workload and method

Dense Qwen3-8B, tensor parallelism across four A100s, batch 1. Raw prompt: `"Explain how a GPU executes tasks. " * 12`;115 formatted prompt tokens;3 generated tokens;17 graph passes. Each GPU uses100 workers,8 scheduler CTAs,100 LM-head partitions,2 communication buffers and the local-reduction readiness guard. Tensor math, task tile shapes, FIFO order, worker assignments and allocation sizes are unchanged.

Each bare process has10 warmups and30 measured invocations. Per invocation we take the maximum rank-local CUDA-event duration, then its process median. Three separate screening processes per eligible variant select the lowest mean process median. Screening data are excluded from12 fresh counterbalanced process pairs. Pairs are the uncertainty units. All valid observations are retained. This measures a full fixed prefill/decode invocation, not a single layer.

## Screening

| Process | Median invocation (ms) |
|---|---:|
| compile-atomic | 154.365 |
| compile-both | 154.618 |
| compile-control | 153.337 |
| compile-parent | 154.251 |
| compile-poll | 153.573 |
| compile-reference | 163.070 |
| mechanism-1-control | 154.710 |
| mechanism-2-atomic | 153.350 |
| mechanism-3-poll | 154.467 |
| mechanism-4-both | 154.774 |
| mechanism-5-both | 154.313 |
| mechanism-6-poll | 154.454 |
| mechanism-7-atomic | 153.992 |
| mechanism-8-control | 154.378 |

## Assigned SM-profiler measurements

One separate instrumented capture per arm follows10 warmups. The profiler is unchanged. Values are aggregate recorded milliseconds divided by100 workers, averaged over four ranks. These concurrent categories are not serial recoverable latency.

| Arm | Compute | Comm | Poll | Barrier | Queue/load | Signaling issue | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| profile-reference | 56.642 | 18.148 | 92.658 | 1.497 | 1.651 | 4.456 | 12.461 |
| profile-candidate | 56.771 | 18.320 | 93.095 | 1.496 | 1.650 | 4.015 | 12.448 |

In these separate captures, signaling-issue ranges average 4.456 ms per worker for the incumbent and 4.015 ms for the candidate. Queue/load averages 1.651 versus 1.650 ms, while dependency polling averages 92.658 versus 93.095 ms. A shorter signaling-issue range does not establish an end-to-end gain: phases overlap across workers, and these are single instrumented captures. They do not isolate a hardware cause.

![Worker phases](worker-phase-accounting.png)

![Worker timelines](worker-timelines.png)

Each timeline uses its rank’s own first actor; GPU clocks are not aligned. Green is inside the task timer, not proof of full arithmetic utilization. Poll time mixes necessary producer waits with detection/runtime effects. Signaling issue-end is not used as a visibility bound. Full instrumentation changes runtime and cannot explain a bare-latency difference by direct subtraction.

| Arm | Mean actor span | Mean work/P | Mean gap |
|---|---:|---:|---:|
| profile-reference | 187.514 | 74.790 | 112.724 |
| profile-candidate | 187.796 | 75.091 | 112.705 |

Work/P holds measured compute and communication durations fixed and divides their sum by100. The gap includes dependencies and runtime/profiler effects; it is not pure scheduler overhead.

| Arm | Data-chain bound | Data + FIFO-chain bound | Maximum actor span |
|---|---:|---:|---:|
| profile-candidate | 140.634 | 150.281 | 187.802 |
| profile-reference | 140.546 | 150.025 | 187.519 |

The chain bounds use that capture’s own measured compute durations, with signaling, transport and dispatch relaxed to zero. They are not predictions of bare latency.

## Validation and limits

Generated tokens, event counters, partial argmax, attention/MLP reductions and selected active-row tensors match the tested FIFO reference. Actual compiled-mode witnesses are checked every trial. Exact graphs and17-pass FIFO worker assignments match. This is agreement on one fixed workload, not an independent full-model proof or general speedup.

Assigned `leepoly/sm-profiler` revision: `71fb1c1629ded75ada34422951f264aa2f3a0832`, unchanged. Source and executed driver hashes are frozen in `source-sha256.json`; source is retained in `executed-source-overlay.tar.gz`. `code-changes.patch` shows the changes. `executed-driver.sh`, each case configuration and run.log record exact commands. Large raw SM traces and tensor snapshots remain on Perlmutter; the ZIP contains compact evidence.

Remote directory: `/pscratch/sd/r/rb895/team24-mpk/runs/global-event-ops-20261125-36`.

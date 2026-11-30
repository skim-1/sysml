# Immutable counts in prefetched task descriptors

No reliable improvement established; keep the incumbent.

Allocation **61985360**, node `nid200396`, four A100s; **6,168 numerical/config rank-trial checks passed**. Selected `compile-dependency` mode1.

Incumbent median **143.947 ms**; candidate median **143.977 ms**. Mean paired benefit **-0.429 ms**, descriptive 95% t interval **[-1.535,+0.677] ms**. Positive means faster.

![Fresh confirmation](fresh-confirmation.png)

## Hypothesis and changes

Each task descriptor is already copied into shared memory. The immutable event-count table was still read separately during dependency waiting and completion signaling. This experiment carries two8-bit counts beside a16-bit variant ID in the existing32-bit variant word. Host validation checks all counts, variant ranges, ownership/index rules and per-task roundtrips. Compile-time assertions preserve descriptor size128,alignment16,and event/input offsets. The count lookup for the separate local-reduction guard remains unchanged. Atomic operations, memory ordering and NVSHMEM APIs are unchanged. This changes descriptor encoding, with a strict cache-compatibility guard; it does not change tensor math or task order.

| Mode | Change |
|---:|---|
| 0 | Original128-byte descriptor and separate count lookup. |
| 1 | Use a cached dependency count in the worker wait. |
| 2 | Use a cached trigger count after the original completion atomic. |
| 3 | Both cached counts. |

## Workload and method

Dense Qwen3-8B, tensor parallelism across four A100s, batch 1. Raw prompt: `"Explain how a GPU executes tasks. " * 12`;115 formatted prompt tokens;3 generated tokens;17 graph passes. Each GPU uses100 workers,8 scheduler CTAs,100 LM-head partitions,2 communication buffers and the local-reduction readiness guard. Tensor math, task tile shapes, FIFO order, worker assignments and allocation sizes are unchanged.

Each bare process has10 warmups and30 measured invocations. Per invocation we take the maximum rank-local CUDA-event duration, then its process median. Three separate screening processes per eligible variant select the lowest mean process median. Screening data are excluded from12 fresh counterbalanced process pairs. Pairs are the uncertainty units. All valid observations are retained. This measures a full fixed prefill/decode invocation, not a single layer.

## Screening

| Process | Median invocation (ms) |
|---|---:|
| compile-both | 144.188 |
| compile-control | 143.280 |
| compile-dependency | 144.047 |
| compile-parent | 144.275 |
| compile-reference | 145.422 |
| compile-trigger | 143.261 |
| mechanism-1-control | 144.379 |
| mechanism-2-dependency | 144.056 |
| mechanism-3-trigger | 153.355 |
| mechanism-4-both | 144.136 |
| mechanism-5-both | 144.870 |
| mechanism-6-trigger | 142.954 |
| mechanism-7-dependency | 143.047 |
| mechanism-8-control | 144.188 |

## Assigned SM-profiler measurements

One separate instrumented capture per arm follows10 warmups. The profiler is unchanged. Values are aggregate recorded milliseconds divided by100 workers, averaged over four ranks. These concurrent categories are not serial recoverable latency.

| Arm | Compute | Comm | Poll | Barrier | Queue/load | Signaling issue | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| profile-reference | 48.051 | 18.371 | 90.628 | 1.502 | 1.619 | 4.455 | 12.622 |
| profile-candidate | 47.908 | 18.599 | 91.787 | 1.495 | 1.624 | 4.495 | 12.604 |

In these separate captures, signaling-issue ranges average 4.455 ms per worker for the incumbent and 4.495 ms for the candidate. Queue/load averages 1.619 versus 1.624 ms, while dependency polling averages 90.628 versus 91.787 ms. A shorter signaling-issue range does not establish an end-to-end gain: phases overlap across workers, and these are single instrumented captures. They do not isolate a hardware cause.

![Worker phases](worker-phase-accounting.png)

![Worker timelines](worker-timelines.png)

Each timeline uses its rank’s own first actor; GPU clocks are not aligned. Green is inside the task timer, not proof of full arithmetic utilization. Poll time mixes necessary producer waits with detection/runtime effects. Signaling issue-end is not used as a visibility bound. Full instrumentation changes runtime and cannot explain a bare-latency difference by direct subtraction.

| Arm | Mean actor span | Mean work/P | Mean gap |
|---|---:|---:|---:|
| profile-reference | 177.248 | 66.422 | 110.826 |
| profile-candidate | 178.511 | 66.506 | 112.005 |

Work/P holds measured compute and communication durations fixed and divides their sum by100. The gap includes dependencies and runtime/profiler effects; it is not pure scheduler overhead.

| Arm | Data-chain bound | Data + FIFO-chain bound | Maximum actor span |
|---|---:|---:|---:|
| profile-candidate | 130.377 | 140.856 | 178.523 |
| profile-reference | 130.105 | 139.676 | 177.252 |

The chain bounds use that capture’s own measured compute durations, with signaling, transport and dispatch relaxed to zero. They are not predictions of bare latency.

## Validation and limits

Generated tokens, event counters, partial argmax, attention/MLP reductions and selected active-row tensors match the tested FIFO reference. Actual compiled-mode witnesses are checked every trial. Exact graphs and17-pass FIFO worker assignments match. This is agreement on one fixed workload, not an independent full-model proof or general speedup.

Assigned `leepoly/sm-profiler` revision: `71fb1c1629ded75ada34422951f264aa2f3a0832`, unchanged. Source and executed driver hashes are frozen in `source-sha256.json`; source is retained in `executed-source-overlay.tar.gz`. `code-changes.patch` shows the changes. `executed-driver.sh`, each case configuration and run.log record exact commands. Large raw SM traces and tensor snapshots remain on Perlmutter; the ZIP contains compact evidence.

Remote directory: `/pscratch/sd/r/rb895/team24-mpk/runs/packed-task-counts-20261125-39`.

# Trigger metadata: controlled runtime experiments

Allocation **61981972**, node `nid001360`, four A100s. **6,808 rank/trial checks pass.**

Selected **compile-hoist**, mode 1. Incumbent median **154.585 ms**, candidate **154.650 ms**. Mean paired benefit **+0.108 ms**, descriptive 95% t interval **[-0.432, +0.649] ms**. Positive means faster.

No improvement established. Keep the incumbent and continue the search.

![Fresh confirmation](fresh-confirmation.png)

## Hypothesis and changes

The prior single-producer store path added a metadata predicate before its atomic fallback, which retained a metadata read after a memory-clobbering atomic operation. This round tests load placement, reuse and the signaling primitive separately. It does not assume that this extra source-level read caused the earlier regression. Generated code and measured latency determine what happened.

| Mode | Change |
|---:|---|
| 0 | Original atomic signaling; fresh rebuild control. |
| 1 | Read immutable trigger count once before the atomic; retain original event handling. |
| 2 | Cache that count; single-producer EMPTY events use an atomic fast path with the eligibility predicate and unused bookkeeping skipped. |
| 3 | Same cached predicate as mode2, using a proven single-producer release-store. |
| 4 | Read the immutable count through __ldg before the atomic; retain original event handling. |

The legacy-store cached library is a diagnostic only. Four new variants are eligible for selection. Modes 2/3 reuse the actual host graph validator: 4,709 single-producer events per GPU precede local pass end. Mode 2 keeps atomic increments, so mode 2 versus mode 3 holds the predicate/bookkeeping design constant while changing the eligible completion operation. Three screening processes per variant give descriptive comparisons, not independent confirmation of every contrast.

Mode 4 reads only initialization-time metadata, never mutable completion counters, through the [CUDA read-only load](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#read-only-data-cache-load-function). Producer/consumer synchronization keeps the existing release/acquire protocol; mode3 substitutes release-stores only for validated single-producer events. Unsupported option/cache combinations are rejected.

## Workload and measurement

Dense Qwen3-8B; tensor parallelism across four A100s; batch 1; raw prompt `"Explain how a GPU executes tasks. " * 12`;115 formatted prompt tokens;3 generated tokens;17 graph passes. Per GPU:100 workers,8 scheduler CTAs,100 LM-head partitions,2 receive buffers and the local-reduction guard. Attention/GEMM code, tensor math, tile shapes, task descriptors, FIFO order, worker assignments and GPU allocation layout are unchanged.

Every bare process uses 10 warmups and 30 measured invocations. Each invocation is the maximum rank-local CUDA-event duration. Selection uses the smallest mean of three screening process medians; those data are excluded from 12 fresh counterbalanced process pairs. Pairs, not ranks or repeated invocations, are the uncertainty units. Measurements cover the full fixed prefill/decode invocation. All valid observations are retained.

## Screening

| Case | Process median (ms) |
|---|---:|
| compile-atomic | 157.863 |
| compile-control | 153.239 |
| compile-hoist | 153.520 |
| compile-parent | 153.516 |
| compile-readonly | 154.757 |
| compile-reference | 155.056 |
| compile-store | 155.873 |
| legacy-store | 155.838 |
| mechanism-1-control | 153.183 |
| mechanism-10-control | 154.499 |
| mechanism-2-hoist | 154.905 |
| mechanism-3-atomic | 157.798 |
| mechanism-4-store | 157.089 |
| mechanism-5-readonly | 153.668 |
| mechanism-6-readonly | 153.433 |
| mechanism-7-store | 156.068 |
| mechanism-8-atomic | 156.886 |
| mechanism-9-hoist | 153.394 |

## Assigned SM-profiler evidence

One separate fully instrumented capture per arm follows ten warmups. Full tracing changes performance; these categories cannot be subtracted from bare latency. Values below are recorded milliseconds per worker, averaged over four ranks.

| Arm | Compute | Communication | Poll | Barrier | Queue/load | Signaling issue | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| profile-reference | 56.660 | 18.067 | 92.466 | 1.497 | 1.654 | 4.461 | 12.578 |
| profile-candidate | 56.743 | 18.729 | 93.870 | 1.496 | 1.656 | 4.141 | 12.577 |

![Worker phase accounting](worker-phase-accounting.png)

![Worker timelines](worker-timelines.png)

Timelines sample every 50 microseconds from each rank’s own first actor. GPU clocks are not aligned across ranks. Green means inside the task timer, not every arithmetic unit busy. Polling includes necessary producer waits and detection/runtime effects. Concurrent phase differences are not serial recoverable savings. Signaling-end is not used as a visibility bound for stores.

| Instrumented arm | Mean rank actor span | Mean rank work/P | Mean rank gap |
|---|---:|---:|---:|
| profile-reference | 187.382 | 74.727 | 112.655 |
| profile-candidate | 189.212 | 75.472 | 113.740 |

Work/P sums measured compute and communication task durations and divides by 100 workers. The gap includes dependency stalls and runtime/profiler effects; it is not pure scheduler overhead.

| Instrumented arm | Compute-duration data-chain bound | Data + FIFO-chain bound | Maximum rank actor span |
|---|---:|---:|---:|
| profile-candidate | 141.575 | 151.950 | 189.215 |
| profile-reference | 140.641 | 150.069 | 187.385 |

Bounds use each capture’s own measured task durations and relax signaling, transport and dispatch to zero. They are not predictions for bare latency. The assigned `leepoly/sm-profiler` remains unchanged at commit `71fb1c1629ded75ada34422951f264aa2f3a0832`.

The fresh control matches the incumbent persistent entry’s static instruction stream except for assertion source-line immediates. This supports the rebuild control; it does not prove identical runtime addresses, traffic or execution time.

## Validation, limits and exact runs

Generated tokens, event counters, partial argmax, attention/MLP reductions and selected active-row tensors agree with the tested FIFO reference. All four rank traces reconstruct identical worker assignments over 17 passes. This is agreement on one fixed workload, not an independent full-model proof. The kernel reports the actual compiled metadata mode and eligible-event proof count in each trial; the loader checks cache compatibility.

The graph checker validates every distinct frozen graph file structurally and reuses results for unchanged file aliases. Its self-test reproduces all 136 records from study33’s uncached checker; this accelerates analysis, not model execution.

`executed-driver.sh` records every benchmark command. `case-config.json` and `run.log` retain actual flags and output. `execution-context.json` identifies the allocation. `source-sha256.json` and `executed-source-overlay.tar.gz` freeze 17 source files, compiled-library hashes and raw assigned-profiler trace identities. `code-changes.patch` shows the source changes. Raw large traces and tensor snapshots stay remote; the ZIP contains compact evidence and analysis artifacts.

Exact remote directory: `/pscratch/sd/r/rb895/team24-mpk/runs/trigger-metadata-20261125-34`.


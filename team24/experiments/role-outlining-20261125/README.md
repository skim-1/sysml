# Scheduler role function boundaries

No reliable improvement established; keep the incumbent.

Allocation **61986829**, node `nid001064`, four A100s; **6,168 numerical/config rank-trial checks passed**. Selected `compile-scheduler` mode2.

Incumbent median **153.781 ms**; candidate median **154.921 ms**. Mean paired benefit **-1.037 ms**, descriptive 95% t interval **[-2.107,+0.033] ms**. Positive means faster.

![Fresh confirmation](fresh-confirmation.png)

## Hypothesis and changes

The original zero-lending entry retains a lender branch that valid blocks cannot take: the branch requires blockIdx.x to be at least the launch grid size. Its inlined worker implementation increases the persistent entry code size. This round tests separate device functions while retaining the original entry policy. Permanent schedulers enter their helper once for their lifetime, not once per task. Actual generated symbols verify that the compiler honored the no-inline hint. This is a code-organization hypothesis; instruction-cache behavior is not measured by these traces. Tensor task source, descriptors, runtime configuration layout and memory ordering are unchanged. NVIDIA documents [function qualifiers](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#noinline-and-forceinline) and [code growth from forced inlining](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compile-time.html#avoid-excessive-forceinline-functions); neither source establishes an MPK speedup.

| Mode | Change |
|---:|---|
| 0 | Original forced-inline role helpers. |
| 1 | Outline the cold lender helper into a separate device function. |
| 2 | Outline the permanent scheduler helper. |
| 3 | Both role helpers outlined. |

## Workload and method

Dense Qwen3-8B, tensor parallelism across four A100s, batch 1. Raw prompt: `"Explain how a GPU executes tasks. " * 12`;115 formatted prompt tokens;3 generated tokens;17 graph passes. Each GPU uses100 workers,8 scheduler CTAs,100 LM-head partitions,2 communication buffers and the local-reduction readiness guard. Tensor math, task tile shapes, FIFO order, worker assignments and allocation sizes are unchanged.

Each bare process has10 warmups and30 measured invocations. Per invocation we take the maximum rank-local CUDA-event duration, then its process median. Three separate screening processes per eligible variant select the lowest mean process median. Screening data are excluded from12 fresh counterbalanced process pairs. Pairs are the uncertainty units. All valid observations are retained. This measures a full fixed prefill/decode invocation, not a single layer.

## Screening

| Process | Median invocation (ms) |
|---|---:|
| compile-both | 156.919 |
| compile-control | 156.547 |
| compile-lender | 157.243 |
| compile-parent | 154.638 |
| compile-reference | 155.202 |
| compile-scheduler | 153.963 |
| mechanism-1-control | 153.607 |
| mechanism-2-lender | 156.331 |
| mechanism-3-scheduler | 154.953 |
| mechanism-4-both | 156.174 |
| mechanism-5-both | 156.876 |
| mechanism-6-scheduler | 154.134 |
| mechanism-7-lender | 157.673 |
| mechanism-8-control | 153.237 |

## Assigned SM-profiler measurements

One separate instrumented capture per arm follows10 warmups. The profiler is unchanged. Values are aggregate recorded milliseconds divided by100 workers, averaged over four ranks. These concurrent categories are not serial recoverable latency.

| Arm | Compute | Comm | Poll | Barrier | Queue/load | Signaling issue | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| profile-reference | 56.704 | 18.335 | 92.605 | 1.497 | 1.647 | 4.456 | 12.408 |
| profile-candidate | 56.836 | 18.508 | 92.628 | 1.478 | 1.749 | 4.496 | 12.334 |

In these separate captures, signaling-issue ranges average 4.456 ms per worker for the incumbent and 4.496 ms for the candidate. Queue/load averages 1.647 versus 1.749 ms, while dependency polling averages 92.605 versus 92.628 ms. A shorter signaling-issue range does not establish an end-to-end gain: phases overlap across workers, and these are single instrumented captures. They do not isolate a hardware cause.

![Worker phases](worker-phase-accounting.png)

![Worker timelines](worker-timelines.png)

Each timeline uses its rank’s own first actor; GPU clocks are not aligned. Green is inside the task timer, not proof of full arithmetic utilization. Poll time mixes necessary producer waits with detection/runtime effects. Signaling issue-end is not used as a visibility bound. Full instrumentation changes runtime and cannot explain a bare-latency difference by direct subtraction.

| Arm | Mean actor span | Mean work/P | Mean gap |
|---|---:|---:|---:|
| profile-reference | 187.653 | 75.040 | 112.614 |
| profile-candidate | 188.029 | 75.344 | 112.685 |

Work/P holds measured compute and communication durations fixed and divides their sum by100. The gap includes dependencies and runtime/profiler effects; it is not pure scheduler overhead.

| Arm | Data-chain bound | Data + FIFO-chain bound | Maximum actor span |
|---|---:|---:|---:|
| profile-candidate | 141.514 | 151.266 | 188.034 |
| profile-reference | 140.729 | 150.299 | 187.662 |

The chain bounds use that capture’s own measured compute durations, with signaling, transport and dispatch relaxed to zero. They are not predictions of bare latency.

## Validation and limits

Generated tokens, event counters, partial argmax, attention/MLP reductions and selected active-row tensors match the tested FIFO reference. Actual compiled-mode witnesses are checked every trial. Exact graphs and17-pass FIFO worker assignments match. This is agreement on one fixed workload, not an independent full-model proof or general speedup.

Assigned `leepoly/sm-profiler` revision: `71fb1c1629ded75ada34422951f264aa2f3a0832`, unchanged. Source and executed driver hashes are frozen in `source-sha256.json`; source is retained in `executed-source-overlay.tar.gz`. `code-changes.patch` shows the changes. `executed-driver.sh`, each case configuration and run.log record exact commands. Large raw SM traces and tensor snapshots remain on Perlmutter; the ZIP contains compact evidence.

Remote directory: `/pscratch/sd/r/rb895/team24-mpk/runs/role-outlining-20261125-42`.

# MPK runtime hill climb: single-store-20261124

Allocation **61947707**, four A100s, node `nid001024`. All 5,208 rank/trial correctness records pass.

**compile-store**: previous-best median **154.002 ms**, candidate **156.517 ms** (1.63% higher median latency). Mean paired benefit **-4.166 ms**, descriptive 95% t interval **[-6.198, -2.133] ms**.

The candidate is slower in this confirmation: the entire paired interval favors the incumbent. Retain the incumbent.

![Fresh confirmation](fresh-confirmation.png)

## What stayed fixed

Dense Qwen3-8B; tensor parallelism across four A100s; batch 1; 115 formatted prompt tokens; three generated tokens; 17 graph passes. Raw prompt: `"Explain how a GPU executes tasks. " * 12`. Each GPU has 100 worker blocks and eight scheduler blocks. Two alternating receive buffers, the local-reduction guard and 100 LM-head partitions remain fixed. No attention, tensor math, tiles, data graph or FIFO ordering was changed.

## How the comparison works

The previous best is selected using completed earlier experiments. The single candidate was declared before execution; screening timings are excluded from confirmation. Confirmation uses twelve fresh counterbalanced process pairs, ten warmups and 30 measured invocations per process. Each invocation is summarized by the maximum rank-local CUDA-event duration. Twelve process pairs are the uncertainty units. This measures the fixed prefill/decode invocation, not one transformer layer.

| Pair | Previous best (ms) | Candidate (ms) | Benefit (ms) |
|---:|---:|---:|---:|
| 1 | 154.597 | 156.067 | -1.471 |
| 2 | 154.225 | 163.737 | -9.512 |
| 3 | 153.779 | 156.967 | -3.188 |
| 4 | 153.335 | 161.668 | -8.333 |
| 5 | 153.654 | 155.850 | -2.196 |
| 6 | 154.391 | 158.336 | -3.944 |
| 7 | 154.552 | 164.376 | -9.825 |
| 8 | 153.211 | 157.206 | -3.996 |
| 9 | 153.393 | 155.885 | -2.492 |
| 10 | 154.690 | 155.828 | -1.138 |
| 11 | 154.452 | 155.842 | -1.391 |
| 12 | 153.522 | 156.025 | -2.503 |

## Controls and screening

| Case | Screening process median (ms) |
|---|---:|
| compile-control | 154.664 |
| compile-parent | 153.576 |
| compile-reference | 155.149 |
| compile-store | 156.160 |
| mechanism-1-control | 153.608 |
| mechanism-2-store | 155.933 |
| mechanism-3-store | 156.218 |
| mechanism-4-control | 153.601 |

These screen/process values are descriptive and excluded from confirmation. They do not establish an independent speedup for every control. Source and compiled-configuration witnesses distinguish the controls from accidentally reusing a cached library.

## Single-producer completion signaling

The existing worker publishes a local task completion by atomically incrementing an event counter. The prototype replaces that operation with a release-store of the current iteration for local EMPTY events that have exactly one producer. The eligible EMPTY-event path also skips unused event-dispatch bookkeeping. Shared counters and BEGIN/END/termination controls keep their existing handling. Task ordering, task-to-worker assignments, attention/GEMM code, data graphs, buffers and allocation layout are unchanged.

A host-side graph validator checks the supported control structure, exact producer count and topological local dependencies. It also includes the existing local-reduction guard. Every eligible producer must precede the local pass-end task, so a later pass cannot overtake its completion store. Unsupported graphs are rejected before execution. The actual C++ validator proves 4,709 events on each GPU: 80,053 completion operations per GPU over 17 passes. The compiled proof tuple and cache metadata are checked in every trial.

The local counter store uses release ordering; consumers retain their original acquire checks. Remote-event updates and events with several producers keep atomics. This changes the synchronization implementation, not the mathematical computation. A positive comparison would establish the combined fast path; it would not isolate the store from the removed EMPTY-event bookkeeping. Numerical agreement and matching final counters provide separate checks; agreement with FIFO is not a general proof for arbitrary graphs.

A release-store need not have become globally visible when its timer ends. Therefore this report calls that phase **signaling issue** and deliberately omits readiness/detection-latency estimates based on signal-end timestamps. Compute-only dependency/FIFO bounds remain valid relaxations: signaling, dispatch and transport are assigned zero cost. No extra instrumentation fence is added to the candidate.

## Does this target occur on a dependency chain?

A read-only audit of the earlier baseline finds 1,258 eligible tasks among 7,429 tasks on its compute-duration longest path. They are mainly residual linear tasks. Their recorded signaling ranges total 1.755 ms along that selected path. This shows that the candidate touches tasks on a dependency chain; it does not establish that their signaling is delaying total execution.

The path is selected using compute durations only. Signaling ranges include profiling/bookkeeping and can overlap dependent work, so their sum is neither a recoverable saving nor a speedup bound. End-to-end fresh timing remains the decision criterion. See `baseline-chain-signaling-audit.json`.

## Another idea ruled out before implementation

Could workers batch adjacent updates to a shared completion counter? In the earlier baseline, each rank has 194,004 local shared-counter completions over 17 passes, but every consecutive same-counter run on a FIFO worker has length one. Simple per-worker consecutive-update batching therefore eliminates zero updates in this graph. Cross-worker aggregation would require a different protocol and its own overhead; no benefit is inferred. See `shared-counter-runs-audit.json`.

## Assigned SM profiler

One separate fully instrumented invocation per arm follows ten warmups. Profile allocation: 61947707, node nid001024. Each case uses the unchanged assigned `leepoly/sm-profiler`. Full tracing perturbs runtime; these values must not be subtracted from the bare latency.

| Instrumented arm | Compute | Communication | Poll | Barrier | Queue/load | Signaling issue | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous best | 56.717 | 18.455 | 93.059 | 1.497 | 1.651 | 4.457 | 12.464 |
| compile-store | 57.088 | 19.260 | 94.111 | 1.492 | 1.645 | 4.176 | 12.524 |

Values are recorded ms per worker, averaged over four ranks. Polling includes necessary producer waits as well as detection delay. Concurrent waits are not additive serial savings. Green task timing does not mean every arithmetic unit is busy.

![Assigned profiler phase accounting](worker-phase-accounting.png)

![Assigned-profiler worker timelines](worker-timelines.png)

Each row is one worker block. Timelines sample at 50 µs using each rank’s own first actor as its origin; GPU clocks are not cross-aligned. Short events can disappear in this view. Exact raw CSV files and tensor snapshots remain in the remote run directories identified in the provenance manifest.

## Work-conserving lower bound and gap

For one GPU, T_work = sum of measured compute/communication task durations divided by 100 workers. This relaxes dependencies and dispatch costs. The actor-span minus T_work gap therefore contains necessary dependency stalls as well as runtime effects; it is not a pure scheduler-overhead measurement.

| Instrumented arm | Mean rank actor span (ms) | Mean rank work/P (ms) | Mean rank gap (ms) |
|---|---:|---:|---:|
| profile-reference | 188.299 | 75.172 | 113.127 |
| profile-candidate | 190.295 | 76.347 | 113.947 |

Each value averages the four independently measured rank-local quantities. The critical-chain bounds below use the dependency graph across ranks and measured task durations, without aligning GPU clock origins.

## Did completion signaling become cheaper?

Recorded signaling-issue ranges average 4.457 ms per worker for the incumbent and 4.176 ms for the candidate. The phase also includes runtime bookkeeping and profiling. It covers all task completions, including those that retain atomic operations. The store timer does not bound visibility, so it is not a direct completion-detection latency measurement. Concurrent worker phase differences cannot be added as serial end-to-end savings.

![Completion issue and worker polling](completion-signaling.png)

| Instrumented arm | Data-chain bound | Data + FIFO-chain bound | Maximum rank actor span |
|---|---:|---:|---:|
| profile-candidate | 142.254 | 152.370 | 190.303 |
| profile-reference | 141.110 | 150.992 | 188.304 |

Bounds use each capture’s own measured task durations and relax dispatch, signaling and transport costs. A lower measured-duration bound with the same graph is not a shorter dependency structure or a promised speedup.

## Observed local producer-to-consumer handoffs

We match the same task/pass consumers that were already inside their polling phase when the last required local producer entered signaling, in both captures. The interval ends when the consumer leaves polling. This uses signaling-start as a lower endpoint; it never treats a release-store timer end as a visibility guarantee. Remote-input and reduction/control cases are excluded.

| Consumer input | Matched intervals | Incumbent median (us) | Candidate median (us) | Incumbent P95 (us) | Candidate P95 (us) |
|---|---:|---:|---:|---:|---:|
| Single-producer input | 177091 | 1.616 | 1.880 | 1.928 | 2.248 |
| Other local input | 649572 | 1.600 | 1.792 | 1.952 | 2.128 |

Table percentiles average four rank-local percentiles, not one pooled percentile. The interval includes signaling issue/visibility, polling detection and timer/runtime overhead. It is not pure scheduler latency, cannot isolate the store visibility cost, and is not serial recoverable time. These are two separate instrumented captures, not extra independent timing trials.

![Matched local producer-to-consumer intervals](handoff-intervals.png)

## What the compiler inspection does and does not explain

Rank-zero bare kernels report the same 255 registers, 896-byte stack and 2,288-byte shared allocation. The persistent entry has 21,288 static instructions in the fresh control and 21,344 in the candidate. Static local-load sites change from 227 to 229; call and local-store site counts remain unchanged. These are static counts, not measured executed spills or cache misses. They do not identify the cause of the regression. The candidate changes both the event predicate/control flow and the completion operation; end-to-end timing alone cannot separate those effects.

All four assigned-profiler rank captures reconstruct the same FIFO worker assignment over all 17 passes. Reconstruction is checked against recorded task types/counts; the CPU mapping checks and numerical checks provide separate evidence.

## Most useful follow-up

Use a control with the same eligibility branch and EMPTY-event bookkeeping but retain the original atomic increment. Also test loading the immutable trigger count once and reusing it across the atomic operation. The present fast path checks that metadata before the branch, while the retained atomic body reads it after a memory-clobbering operation. These controls would separate predicate/metadata cost from changing the signaling primitive. They are proposed experiments, not an established fix or speedup. Fresh uninstrumented comparisons remain necessary.

## Validation and limits

5,208 rank/trial records pass token, counter, partial-argmax, attention/MLP reduction and selected active-row tensor agreement with the tested FIFO reference. Exact task-graph and compiled configuration checks pass. All zero-lending role counters remain zero. This is agreement with FIFO, not an independent full-model reference proof.

This candidate is tested on the zero-lending runtime path. One model, batch and prompt are tested. Each bare confirmation uses one allocation; SM captures may use a separate allocation, identified above. A positive result should be confirmed on another allocation and workload. A negative result rules out this tested implementation/configuration, not every possible scheduling design. Both the parent and these controls retain FIFO task ordering; no dynamic reassignment or work stealing is being claimed.

## Reproduction and evidence

The per-study commands are saved in `executed-driver.sh`. Additional drivers and restarts are identified in `execution-context.json` and documented below. `run-allocation.sh` records the GPU allocation and runs the study as its main command. `case-config.json` and `run.log` in each remote case record the actual settings and output. `execution-context.json` identifies the allocation. `source-sha256.json` and `executed-source-overlay.tar.gz` identify the executed source, libraries, assigned profiler and raw traces.


Machine-readable results: `fresh-pairs.csv`, `screening-latency.csv`, `holdout-summary.json`, `correctness-analysis.json`, `runtime-config-validation.json` and, where collected, `nsight-invocations.csv` and `profile-accounting.json`.

Exact remote run directory: `/pscratch/sd/r/rb895/team24-mpk/runs/single-store-20261124-33`.


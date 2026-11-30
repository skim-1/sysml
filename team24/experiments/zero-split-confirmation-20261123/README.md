# Faster FIFO runtime configuration: independent confirmation

**Perlmutter job 61897094 completed successfully.** The zero-lending split runtime has **1.61% lower median latency** on this workload: **153.814 ms versus 156.333 ms**. All six new process pairs favor it, and all 2,328 rank/trial correctness checks pass.

This is a faster **implementation/configuration of FIFO**, not evidence that a new task-order policy beats FIFO. Both cases have the same task graph and worker queue order. No scheduler block is borrowed or dynamically reassigned in the winning configuration.

## Confirmation result

| Configuration | Six fresh process medians (ms) | Median of process medians (ms) |
|---|---|---:|
| Original FIFO | 156.331, 155.324, 156.462, 155.080, 156.574, 156.336 | 156.333 |
| Zero-lending split runtime | 154.731, 154.423, 153.186, 154.429, 153.161, 153.204 | 153.814 |

The mean paired benefit is **2.162 ms**, with descriptive 95% t interval **[0.840, 3.484] ms**. This interval uses six process pairs, not the 360 repeated invocations as independent samples. The candidate was fixed using the earlier run-26 lead; run-26 timings are excluded from this confirmation. The positive direction appears in two allocations, but other models and workloads remain untested.

![Independent paired confirmation](confirmation-latency.png)

## What we changed

The earlier dynamic runtime introduced a split worker entry, explicit shared worker state, prepare-stream synchronization and runtime bookkeeping for finite epochs. The diagnostic mode `MPK_IDENTITY_CONTROL=zero_split` retains that compiled/runtime path but sets the number of borrowed blocks to zero. It also restores original FIFO control-event routing. Without that restoration, dynamic variants pin control events to scheduler 0 and change worker assignment across iterations, which would confound the comparison.

The saved configuration uses:

```text
queue policy: FIFO
runtime policy: dynamic_state
identity control: zero_split
workers: 100
scheduler CTAs: 8
borrowed blocks: 0
unified worker entry: disabled
chunked handoff: disabled
```

The implementation is in the executed source snapshot's `python/mirage/mpk/persistent_kernel.py`, `include/mirage/persistent_kernel/persistent_kernel.cuh` and `demo/qwen3/demo.py`. `MPK_ALLOW_ZERO_LENDING` permits this diagnostic configuration and retains original control routing. The explicit identity-mode and compiled-cache checks prevent loading a different runtime configuration accidentally.

This path still contains bookkeeping intended for lending. The result does not establish that those extra operations are intrinsically beneficial. Code generation, memory layout, dispatch and execution timing differ; the experiment has not isolated which change causes the benefit. Static stack size and instruction counts cannot answer that question alone. This remains an opt-in experimental configuration, with original FIFO preserved as the default.

## Workload and measurement

Qwen3-8B; four A100s on one Perlmutter node; batch 1; raw prompt `"Explain how a GPU executes tasks. " * 12`; 115 formatted prompt tokens; three generated tokens; 17 graph passes. Both cases use 100 LM-head partitions, two alternating receive buffers and the local-reduction readiness guard. Tensor math, attention, tile sizes, communication volume and GPU count are unchanged.

Two initial sanity-check processes are excluded from the comparison. Twelve new processes run in the fixed order FIFO/candidate, candidate/FIFO, repeated three times. Each process has ten warmups and 30 measured invocations. CUDA events measure the fixed prefill/decode invocation; the metric is the maximum rank-local duration across four ranks. It is not a single-layer latency measurement. Model loading, compilation and trace serialization are outside that interval.

## What the assigned SM profiler shows

One separate full-profile invocation per case follows ten warmups, using the unchanged assigned `leepoly/sm-profiler`. All four rank traces reconstruct the same task graph and the same worker-by-task assignment over all 17 passes. Dynamic role counters are zero, confirming that no borrowed work ran.

| Instrumented case | Compute | Send tasks | Dependency poll | Block barrier | Queue/load | Signaling | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original FIFO | 56.787 | 18.181 | 94.036 | 1.499 | 1.641 | 4.504 | 12.481 |
| Zero-lending split runtime | 56.750 | 18.261 | 92.262 | 1.498 | 1.658 | 4.463 | 12.517 |

Values are ms per worker, averaged across four ranks. The candidate records about 1.77 ms less dependency polling per worker in these captures. Compute/send sums are close. This is consistent with shorter stalls, but does not prove a 1.77 ms removable polling-loop cost: readiness timing, runtime behavior, instrumentation and critical-task durations interact. Concurrent worker waits are not additive serial savings.

![Instrumented worker time accounting](worker-phase-accounting.png)

![Assigned-profiler worker timelines](worker-timelines.png)

Each row is one worker block. These timelines use 50 µs samples and each GPU's own first recorded actor as its origin. Short events can disappear at this scale; the exact CSV ranges remain available. Green means inside a task timer, not full arithmetic-unit utilization.

| Instrumented case, ms | Data chain | Data + FIFO chain | Maximum rank actor span |
|---|---:|---:|---:|
| profile-reference | 142.115 | 151.774 | 189.136 |
| profile-candidate | 140.779 | 150.338 | 187.418 |

These bounds use each case's own measured task durations and relax signaling, transport and dispatch costs to zero. The graph and FIFO edges are identical; the lower measured-duration chain does **not** mean the dependency structure became shorter. Full profiling changes execution time, so these values must not be subtracted from the uninstrumented latency. GPU clocks are not cross-aligned.

## Validation and remaining uncertainty

All **2,328 rank/trial records** pass output-token, event-counter, partial-argmax, final reduction and selected active-row tensor checks. Final active-row logits, RMSNorm, attention-reduction and MLP values agree bitwise with FIFO. This is agreement with the tested FIFO reference, not an independent full-model reference proof. Exact graph checks and all four full-trace ownership checks pass. All dynamic role counters remain zero.

The [compiler-order hill climb](../compiler-hillclimb-20261123/README.md) is a separate result: 6,401 candidate evaluations produced a small training-model improvement, but its fresh GPU comparison was inconclusive. This confirmation must not be used as evidence that the reordered graph or work stealing helped.

The next useful diagnostic is to remove or isolate individual pieces of the zero-lending runtime while retaining the exact queue order, then check whether the benefit survives. That would distinguish code-generation/memory-layout effects from useful runtime changes. We have not performed that additional ablation or claimed an optimal implementation.

## Evidence and exact commands

`run-confirmation.sh` and `submitted-script.sh` contain the actual commands, CLI options, cached-library paths and process order. `experiment-plan.json` predates the confirmation. `holdout-summary.json`, `latency-summary.json` and `process-results.csv` retain the measurements. `correctness-analysis.json`, `completeness-validation.json`, `identical-task-graphs.json`, `zero-role-validation.json` and `profile-ownership-validation.json` contain validation results. `source-sha256.json` freezes source, libraries, profiler version and raw trace identities; `executed-source-overlay.tar.gz` retains the executed source files.

Remote run: `/pscratch/sd/r/rb895/team24-mpk/runs/zero-split-confirmation-20261123-28`.

Large raw assigned-profiler CSV files and tensor snapshots remain in that remote directory. Compact evidence is retained locally. No default runtime or Google document/poster was changed during this experiment.

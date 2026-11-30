# Static critical-path priority experiment

**Result: implemented and tested; this policy is slower than FIFO on this workload.** Perlmutter job **61483832** completed successfully (exit 0) in 17 minutes 30 seconds. All output-token checks and all 12 rank-trace replays passed. The allocation has ended.

| Policy | Mean uninstrumented invocation latency | Change from FIFO |
|---|---:|---:|
| Original FIFO | 154.699 ms | — |
| Identity dispatch table | 155.312 ms | +0.40% |
| Static critical-path priority | 218.411 ms | **+41.18% slower** |

Each mean uses 20 measured invocations, split between two fresh processes with 3 warmups each. The priority process means were 218.256 and 218.566 ms; FIFO's were 154.754 and 154.645 ms. The slowdown is much larger than the spread between those process means. This is one allocation and one workload, not a claim about every possible priority policy.

![Uninstrumented latency comparison](uninstrumented-latency.png)

The implementation remains opt-in. FIFO is still the default and the recommended baseline. We did not enable this policy as a performance improvement.

## Policy

We calculate each task's weighted remaining dependency-chain length before running MPK. A dependency-valid priority order is projected onto each worker's original task set. Workers execute their resulting queues as FIFO, with the existing dependency checks. Task IDs, descriptors, event counters, math kernels, GPU count, and worker assignments are preserved.

The scheduler reads one precomputed task ID per dispatch slot. No worker-side readiness scan or runtime priority comparison is added. The identity-table control performs the same lookup but retains the original order. This separates table overhead from the effect of reordering.

Unlike the earlier `ready_priority` policy, this policy uses cross-GPU graph dependencies and measured task durations, rather than local downstream task counts and repeated ready-buffer scans.

## Training and limits

The fixed weights are per-task median compute-timer durations from **earlier baseline FIFO trials 1–3**, across their 17 graph passes. Trials 4–5 are excluded from training. Sends receive zero weight because receiver-side arrival duration is unmeasured, matching the earlier relaxed dependency model. Reduction weights include their recorded quiet and arithmetic interval. These are instrumented training weights, not intrinsic kernel costs or a promised runtime bound.

A SHA256 fingerprint checks the complete generated task graph against its training graph. The experiment supports one offline request. It is trained for Qwen3-8B, 115 formatted input tokens, 3 generated tokens, batch 1, four A100s, 96 worker blocks and 12 scheduler blocks per GPU. It does not establish generalization to other models or workloads.

## CPU validation

- All 119,752 non-control tasks appear exactly once in the four-rank schedule.
- Every task retains its original worker residue; rotation of worker assignment inside scheduler partitions is unchanged.
- The graph's 239,500 task/event edges include remote dependencies. Every referenced event's producer count is checked.
- An independent expanded producer/consumer graph plus every proposed per-worker FIFO edge is acyclic.
- Synthetic tests check remote-chain priority, fixed ownership, the identity control, and rejection of a remote cycle or missing producer.
- Existing policy tests still pass.

The priority table changes 10,682 / 7,643 / 8,611 / 6,658 dispatch positions on ranks 0 / 1 / 2 / 3. Control and iteration descriptors are unchanged. All new queue edges follow one global topological order within a pass; no tasks move between passes.

## GPU tests performed

1. Compile and run `fifo`, `static_control`, and `static_critical`; compare every rank's generated token IDs with FIFO.
2. Use fresh-process counterbalanced repetitions in order FIFO, control, critical, critical, control, FIFO. Each process has 3 warmups and 10 measured invocations. Report each invocation's maximum of the four rank-local CUDA-event durations.
3. Collect one measured assigned SM-profiler trace per rank per policy, after a warmup. Profiling timings are reported separately from uninstrumented latency.
4. Replay each trace using that compiled kernel's saved dispatch table. Check task counts, task types, iteration rotation, and local release ordering before attributing dependency wait.

Three matching generated tokens per trial on all ranks are a workload correctness check, not a broad numerical-correctness proof. An acyclic task graph is also not a complete proof of all undocumented kernel side effects. End-to-end output and trace validation remain necessary.

## What the profiler shows

One measured instrumented invocation per policy provides four rank traces. The following are sums across workers divided by 96, then averaged across ranks. They are **worker-time accounting**, separate from the uninstrumented benchmark above.

| Recorded quantity (ms per worker) | FIFO | Identity table | Critical-path priority |
|---|---:|---:|---:|
| Local inputs definitely unfinished | 83.577 | 85.403 | 135.882 |
| Local release-time uncertainty | 3.341 | 3.374 | 3.015 |
| Polling after local inputs definitely ready | 3.315 | 3.301 | 3.496 |
| Remote dependency polling | 2.012 | 2.676 | 49.777 |
| Task work / 96, including sends | 77.933 | 77.887 | 75.506 |
| Gap from task-work bound | 113.308 | 115.904 | 212.961 |
| Unclassified part of that gap | 13.161 | 13.172 | 12.906 |

The priority ordering adds **52.305 ms of local-unfinished polling** and **47.765 ms of remote polling**, while normalized task work falls by 2.427 ms. These changes locate the regression predominantly in dependency stalls. They are not a decomposition of the uninstrumented 63.712 ms slowdown: instrumentation changes timing and the profiled runs have their own spans.

Remote polling means waiting for a remote signal. It can include an upstream producer being queued, waiting for its own inputs, executing, communicating, or having its signal detected. **It does not establish that NVLink itself became slower.** Task counts and descriptors, including communication payloads, are unchanged.

A useful counterexample: consumer polling while its selected local producer is definitely ready but not yet executing **decreases from 4.405 to 3.919 ms per worker**. Yet total latency increases. Improving this one local metric is insufficient if other parts of the dependency pipeline become worse.

![Recorded worker phases](profile-phase-accounting.png)

The yellow section expands sharply under priority ordering. It includes both necessary waiting and effects of scheduling and signaling. Green/blue task timers do not measure arithmetic-unit utilization or pure network time. The bars show recorded phase time; their unclassified remainder is omitted, and they are not the separately timed uninstrumented invocation latency.

**Interpretation:** the identity-table control shows a small difference, whereas changing the table contents produces a large, repeatable regression in these repetitions. Reordering is therefore the main experimental change associated with the slowdown. Our priority score accounts for weighted graph dependencies but not all effects of queue placement, GPU resource contention, communication progress, or changing task durations. The traces show worse dependency progression; they do not isolate one remote producer or prove a particular fix.

Profiler task IDs are reconstructed from the saved deterministic queue map, not directly emitted by the assigned SM profiler. Counts, types, rotating iteration-start assignments, non-overlapping worker phases, and local producer-release ordering are checked for all 12 traces (6,107,352 task instances). Remote GPU clocks are never subtracted. No range overflow or unfinished profiler ranges were accepted.

## A verified ordering example: waiting before sending

The recorded timelines confirm a specific inversion on GPU 0, worker 16:

- FIFO executes **send 114 before polling for reduction 306**, in all 17 passes.
- Priority executes **reduction 306 before send 114**, in all 17 passes.
- Reduction 306 requires sends from GPUs 1, 2 and 3 (task 140 on each).
- GPU 0's send 114 supplies **GPU 2's reduction 297**.

Thus this worker can wait for incoming data before sending another GPU's needed data. The graph remains acyclic, but its queue order can serialize communication progress across GPUs. We do not identify which remote producer signaled last from unaligned GPU clocks.

Across the 17 passes in the diagnostic traces, reduction 306's median poll grows from **0.832 µs to 191.392 µs**. Send 114's median delay after all its local producers have finished signaling grows from **1.888 µs to 105.184 µs**. These are instrumented, same-GPU observations for this example, not a breakdown of the entire regression. The latter interval includes other work, checks and synchronization; it is not pure scheduler overhead.

![Two tasks on the same worker, with their order reversed](send-reduction-inversion.png)

This chart shows pass 12, selected because its priority reduction-poll duration is closest to the median. Each run uses its own send-input release bound as time zero; GPU clocks are not aligned between runs. Yellow is dependency polling, blue is send execution and green is reduction execution. Only these two tasks are shown: blank regions can contain other worker activity and must not be interpreted as idle time.

### Why a dependency-only score missed this

We independently recomputed the one-pass longest path **with each worker's FIFO queue edges included**, using the identical earlier training durations for every policy:

| Fixed-duration model | Longest path |
|---|---:|
| Graph dependencies alone | 7.979 ms |
| Graph dependencies plus original FIFO queue order | 8.033 ms |
| Graph dependencies plus new priority queue order | 10.029 ms |

The priority policy's queue-constrained chain is **24.85% longer than FIFO's** in this model. This is a modeled constraint comparison, not a prediction of the observed 41.18% latency regression: it is one pass, uses fixed instrumented training durations, assigns zero cost to sends, and omits exact transport and synchronization costs.

The original priority score ignored the additional ordering imposed by the fixed worker queues. The planner guaranteed correctness of the dependency order, but that did not guarantee a short queue-constrained chain. The inversion above appears on one modeled longest path and is also verified in the recorded worker order. This provides a concrete mechanism consistent with the growth in remote waiting.

For a future candidate, we should first screen its graph **plus queue** constraints and preserve outbound communication progress before remote-dependent waits where appropriate. Restoring that property may only recover FIFO performance; it is not evidence of a speedup over FIFO. No additional policy was implemented in this experiment.

## Implementation

- `work/mirage/python/mirage/mpk/dispatch_order.py`: host graph planner, fingerprint guard, generated GPU dispatch table.
- `work/mirage/python/mirage/mpk/persistent_kernel.py`: policy selection, compile integration, saved mapping/audit.
- `work/mirage/include/mirage/persistent_kernel/persistent_kernel.cuh`: dispatch-table lookup guarded by `MPK_STATIC_DISPATCH_ORDER`.
- `work/mirage/demo/qwen3/demo.py`: CLI names `static_control` / `static_critical`.
- `work/mirage/tests/check_dispatch_order.py`: independent CPU tests.

`static-priority.patch` contains this increment relative to the previous scheduling experiment. Existing unrelated project edits are preserved.

## Evidence and commands

`training-profile.json`, `cpu-validation.json`, `existing-policy-checks.json`, `static_control-plan.json`, and `static_critical-plan.json` document the preparation. `run-experiment.sh` is the submitted immutable batch driver; `summarize.py` validates outputs; `analyze-profiles.py` reconstructs task identities from the actual tables rather than assuming original FIFO order.

Remote run directory: `/pscratch/sd/r/rb895/team24-mpk/runs/static-priority-20261117-01`.

Local validation, from the project directory:

```sh
work/plot-env/bin/python work/mirage/tests/check_dispatch_order.py
work/plot-env/bin/python outputs/static-priority-20261117/train-and-check.py
work/plot-env/bin/python work/mirage/tests/check_queue_policy.py --graphs outputs/trace-attribution-20261109/graphs --report outputs/static-priority-20261117/existing-policy-checks.json
```

The batch driver contains the exact model, prompt, MPI, compile, benchmark and profiling commands. The priority profile is supplied through `MPK_PRIORITY_PROFILE`; compiled reuse checks the selected policy and resource configuration.

The completed evidence archive, `static-priority-evidence.tar.gz`, contains logs, per-rank benchmark trials, generated source and compiled kernels, saved dispatch maps, profiler validation files, mapped task timelines, and analysis scripts. Raw CSV/Perfetto/official-profiler JSON exports remain in the remote run directory; their CSV SHA256 hashes are in `raw-trace-sha256.json`. Local charts and summary CSVs can be regenerated using `plot-results.py`.

Additional completed analysis commands:

```sh
work/plot-env/bin/python outputs/static-priority-20261117/compare-stages.py
work/plot-env/bin/python outputs/static-priority-20261117/analyze-queue-chains.py
work/plot-env/bin/python outputs/static-priority-20261117/plot-inversion.py
work/plot-env/bin/python outputs/static-priority-20261117/plot-results.py
```

`queue-chain-model.json` contains the exact modeled paths; `send-reduction-inversion-example.json` contains the independently checked trace example; `stage-comparison.json` contains stage totals and the separate relaxed measured-duration chain calculation. The compact archive's SHA256 was verified after transfer to this Mac.

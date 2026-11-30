# Can cross-worker stealing help this workload?

**Finding:** This conservative analysis finds few opportunities that survive even a small assumed stealing cost. It does not support building a complex stealer as the next performance improvement. No stealing policy was implemented or benchmarked in this experiment.

## What we analyzed

Existing assigned SM-profiler traces of baseline FIFO MPK, Qwen3-8B, batch 1, 115 input tokens, 3 generated tokens, four GPUs. Five invocations provide 20 rank traces, each containing 17 graph passes. These are instrumented runs; they are not comparable timing-for-timing with the approximately 155 ms uninstrumented baseline. Ranks from one invocation are not independent trials.

We reused the validated task-ID/graph replay and extracted queue/load and scheduler ranges from the original evidence archive. Task IDs are reconstructed under that captured deterministic FIFO implementation, not directly recorded by the profiler.

## The question, in simple terms

A waiting worker cannot automatically help with any computation it is waiting for: that computation may already be running, may still need inputs itself, or may have been reserved by another worker. We looked specifically for **ready, unstarted work owned by a busy worker**, while a different worker was definitely waiting for an unfinished local input.

MPK loads up to 16 task descriptors into a worker's private buffer. Therefore we separated work not yet prefetched from work already privately held. This distinction matters for implementation: the latter needs an ownership protocol so two workers cannot execute the same task.

## Results

All values below average the 20 rank traces. A “GPU run” means one rank over all 17 passes, not one pass or one worker.

| Measurement | Not yet prefetched | Already in private buffer |
|---|---:|---:|
| Ready candidate tasks overlapping a blocked helper | 195.95 | 2,011.10 |
| Union of confirmed overlap intervals per GPU run | 0.059 ms | 0.643 ms |
| Tasks passing the timing test with zero assumed cost | 47.60 | 808.35 |
| With 0.5 µs assumed cost | 18.30 | 375.25 |
| With 1 µs assumed cost | 5.95 | 152.85 |
| With 2 µs assumed cost | 0.30 | 19.35 |
| With 5 µs assumed cost | 0 | 0 |

**These are hypothetical cost scenarios, not measured stealing overheads.** Counts are individual candidates; multiple candidates may compete for the same helper. They cannot be added up as a realizable schedule. Overlap unions are wall time within each GPU's own clock, not aggregate worker time. The two columns can overlap in time and must not be added as a runtime saving.

Every task passing even the zero-cost test was an MLP activation (SiLU/multiply), rather than attention, a matrix multiplication, or a send. No passing candidate had zero slack in the existing relaxed global dependency model. At 1 µs or higher, none was within 2 µs of that model's longest path. This does not prove that executing them earlier could never change runtime: model slack holds measured durations fixed and omits exact remote arrival timing and resource contention.

![Confirmed opportunities and hypothetical cost sensitivity](stealing-opportunities.png)

Left: each dot is one rank trace; bars are means. The chart counts intervals with all our required conditions, before requiring enough capacity to complete a task. Right: a candidate must start before its original owner would claim it (or begin its own dependency poll for private tasks), and its measured execution plus signaling and assumed stealing cost must fit inside the helper's baseline blocked interval. Completion may extend beyond the owner's original claim deadline. Counts fall rapidly as assumed cost increases.

## Exactly how the test works

1. Reconstruct each local task's latest possible ready time from its producers' signaling ends. Remote-dependent readiness cannot be certified from these clocks and is excluded.
2. Use the scheduler partition's dispatch end as a conservative bound by which every task in that partition has been published. Actual per-task publication could be earlier.
3. Match each task to its worker's preceding queue/load range. Before that range starts, it is definitely not yet prefetched; after that range ends, it is definitely privately prefetched. The uncertain interval inside the load timer is excluded.
4. Require its owner to be inside another task's execution timer.
5. Require a different worker to be polling for a local dependency before the last producer's signaling begins. This establishes unfinished inputs. Queue/load intervals and remote NVSHMEM waits are not treated as interruptible idle time.
6. Ask whether the helper has enough continuous baseline wait to execute the candidate and its completion signaling, including an assumed extra cost. This freezes measured durations and does not simulate interference or later dependency changes.
7. Compare candidates with the existing global dependency model, which uses cross-rank graph edges without subtracting timestamps across GPU clocks. Its send edges omit unmeasured arrival duration; it is a relaxed bound, not an exact observed critical path.

All workers use the same CTA/shared-memory configuration; source inspection found selected math kernels encode operands in task descriptors. This is a compatibility screen, not a migration correctness test. Type 107 reductions are excluded because their NVSHMEM quiet ordering needs a separate safety audit. Final control/argmax-reduction tasks are also excluded. Sends were screened separately, but none passed the capacity test.

## What this says about the next implementation

The earlier ready-but-unstarted measurements did not establish that work was still available in a shared queue. This analysis narrows that distinction. Most confirmed overlap here involves privately prefetched work, which is harder to move safely.

A stealing implementation would need atomic ownership/claiming, skip logic for stolen prefetched tasks, and a cooperative block-level path that can run a full task while waiting. The current dependency check is performed by thread 0; a GEMM cannot simply be called from that thread. Those changes add work to a path where the confirmed opportunities are already short.

**Recommendation:** retain FIFO as the performance baseline and report this as evidence against prioritizing stealing for this configuration. The published readiness-bitmap policy and scheduler-count alternatives have already been tested in the Nov 16 experiments; their results belong alongside this analysis. A broader stealing claim would require new trace markers for exact per-task publication/claim, confirmed queue-empty idle intervals, and remote readiness on each GPU's own clock. The present result does not rule out opportunities hidden by those omissions, tasks preempting a helper's later work, or benefits on different workloads.

## Validation and limits

- Queue and scheduler phase sums reconcile with the earlier summaries for all 20 traces.
- Worker assignment, scheduler partition mapping, non-overlapping execution ranges, and at-most-16 tasks per prefetch group are checked.
- Local unfinished-wait totals reconcile with the earlier dependency attribution.
- Interval-query logic passes 12,000 randomized queries against brute force, plus overlap and claim-deadline regression checks.
- All 259 saved example witnesses pass independent arithmetic checks against the mapped task traces.
- No new GPU benchmark was run and no migration safety or speedup is claimed.

## Files and reproduction

- `stealing-analysis.json`: results, scope, assumptions, per-trace statistics and exact timestamp witnesses.
- `per-trace-summary.csv`: 200 rows (20 traces × 2 ownership categories × 5 assumed costs).
- `validation.json`, `extraction-validation.json`: checks.
- `stealing-opportunities.png` / `.pdf`: chart.
- `queue-context-r*-t*.npz`: compact queue and scheduler ranges extracted from the original archive.

Run from the project directory; scripts require the existing source traces and prior dependency-model script:

```sh
# Re-extract queue/scheduler context from the original evidence archive.
work/plot-env/bin/python outputs/work-stealing-analysis-20261117/extract-queue-context.py
# Check the interval queries against brute force.
work/plot-env/bin/python outputs/work-stealing-analysis-20261117/interval_queries.py
# Analyze the 20 traces and save results.
work/plot-env/bin/python outputs/work-stealing-analysis-20261117/analyze-stealing.py
# Recheck saved witnesses, export CSV and render the chart.
work/plot-env/bin/python outputs/work-stealing-analysis-20261117/report.py
```

Original evidence archive SHA256: `712344504f67b4db0273077757aa75773ca070cb4d0f673c99dbae127446f4eb`.

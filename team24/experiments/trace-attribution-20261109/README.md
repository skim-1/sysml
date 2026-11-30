# MPK: locations of possible performance problems

November 9, 2026. Analysis of all 50 November 8–9 instrumented traces: 10 one-GPU controls and 40 four-GPU rank traces. Qwen3-8B, batch 1, 36/115 formatted input tokens, three output tokens. No policy implemented and no fix validated.

## Method and validation

Replay the captured scheduler’s round-robin queues, including rotating graph-start tasks. Validate every worker task count and task type against the captured graph. Reconstruct local producer groups from dependency/trigger event IDs and validate trigger counts, ordering and sequential iterations. Time values match the previous independently validated phase summary for all 50 traces. Task IDs are reconstructed from the captured deterministic policy, not directly recorded by the assigned SM profiler.

A local input release occurs between the last producer signaling-start and the last signaling-end. Polling before the first bound definitely precedes completion of every required input. Polling after the second bound definitely occurs after all required local releases. The interval between the bounds is uncertain. Remote signals are not compared across GPU clocks.

The work-bound gap is actor span minus sum(task durations)/96 on each GPU. Four-GPU rank values are averaged, never added as wall time. Local reduction is included in compute; sends are included in task work. The following categories reconcile exactly for every trace. They describe observed time, not a clean causal scheduler-overhead decomposition.

## Recorded gap, ms per worker

| Configuration | Work-bound gap | Local inputs unfinished | Release uncertainty | Confirmed-ready checks | Remote polling | Barrier | Queue/load | Local signaling | Other + root/control |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1g-short | 38.621 | 31.697 | 1.421 | 0.422 | 0.000 | 0.307 | 0.577 | 1.350 | 2.847 |
| 4g-short | 45.196 | 32.300 | 1.393 | 1.408 | 1.215 | 0.656 | 0.712 | 1.958 | 5.554 |
| 1g-long | 100.677 | 83.912 | 3.483 | 1.011 | 0.000 | 0.745 | 1.373 | 3.280 | 6.875 |
| 4g-long | 111.354 | 82.460 | 3.311 | 3.259 | 1.499 | 1.552 | 1.647 | 4.643 | 12.984 |

## What each requested cause means in these traces

**Scheduler latency.** Queue/load is timed, but combines queue wait, loading and descriptor work. The trace does not mark per-task enqueue publication or an exact readiness instant. Ready-to-start delay includes time while the assigned worker performs earlier work, so it cannot all be charged to the scheduler. We found local ready work coexisting with definitely blocked workers, plus the small same-queue overlaps reported below. This locates opportunities without measuring a policy benefit.

**Readiness scanning.** This runtime path enqueues a graph into fixed worker queues. A worker polls one dependency counter for its current task (or performs an NVSHMEM signal wait). It does not scan a global ready list. Confirmed-ready polling includes standard checks, sleep/backoff and profiler costs. Most four-GPU confirmed-ready check time belongs to tasks already ready when polling began. The conditional detection tails below isolate tasks whose whole readiness envelope lies inside their poll. They remain instrumented timing envelopes, not pure sleep costs.

**Signaling waits.** The separate local-signaling timer contains release atomics and scheduler-queue publication, including any publication loop. Remote-signal polling is measured directly but mixes remote producer progress, transport, signaling and detection. Send task 301 includes put, quiet and remote signal; reduction task 107 includes quiet and arithmetic. There are no internal markers to separate these. Communication-related waiting can propagate into later local dependencies.

**Tile/task skew.** A fan-in group can wait for its last producer. We measure duration spread and the conservative interval in which every other producer has definitely signaled while that last producer has not entered its signaling phase. That interval is a subset of local unfinished-input polling and must not be added again. The late producer can have started late, executed longer, or waited for inputs itself.

## Potential problem locations, with scale

| Configuration | Ready work + blocked workers (union wall ms/rank) | Same-queue blocked-head union wall ms/rank | Traces with same-queue overlap | P95 detection tail, per-trace range (us) |
|---|---:|---:|---:|---|
| 1g-short | 7.322 | 0.000 | 0/5 | 0.608–0.640 |
| 4g-short | 5.707 | 0.032 | 20/20 | 0.576–0.672 |
| 1g-long | 17.679 | 0.000 | 0/5 | 0.608–0.640 |
| 4g-long | 13.545 | 0.109 | 20/20 | 0.576–0.608 |

Ready/blocked overlap is union elapsed time for one rank. Same-queue overlap is a smaller subset. Neither is a speedup bound. The largest same-queue intersections found are only microseconds; switching and ownership costs may consume them. Per-rank wall times cannot be summed across GPUs.

## Producer progress during local input waits

For each local blocked consumer, choose the producer with the latest signaling-start. That producer is a concrete witness that a required input is not yet released. Partition the consumer’s wait by whether this producer has started, is computing, or has completed compute but not started signaling. This partitions recorded local wait, not global critical-path latency. An unstarted producer can itself be waiting on dependencies.

| Configuration | Producer not started | Producer computing | Before signaling | Consumer wait while this producer is itself locally ready but unstarted |
|---|---:|---:|---:|---:|
| 1g-short | 16.270 | 14.898 | 0.529 | 2.553 |
| 4g-short | 17.107 | 14.722 | 0.471 | 1.856 |
| 1g-long | 41.183 | 41.439 | 1.290 | 6.146 |
| 4g-long | 41.370 | 39.964 | 1.126 | 4.347 |

These are normalized consumer-worker milliseconds. The last column is a subset of the first. It identifies ready producer work that has not started while consumers wait for it. Its assigned worker can be busy, and other workers need compatible work and safe ownership before this could be exploited.

Four-GPU local wait most often points directly to attention outputs, linear-with-residual outputs and RMS-normalization outputs. This names the missing output; it does not imply that the corresponding operation itself executes for the whole wait. Its producer may be queued behind other tasks or waiting on earlier inputs.

## Requested alternatives: evidence required, no confirmed fix

| Original brief alternative | What the traces establish | What remains unknown |
|---|---|---|
| Per-SM queues / work stealing | Same-GPU ready work and blocked workers coexist. Four-GPU same-queue head blocking also exists, with very short windows. | Safe ownership, compatibility, transfer cost and critical-path impact. No demonstrated speedup. |
| Hierarchical scheduling across GPUs | Cross-GPU sends and remote-signal waits exist. | No hierarchical-dispatch bottleneck or validated cross-GPU critical path established. |
| Readiness bitmap | Standard counter checks and sub-microsecond conditional detection tails are measurable. | No global scan in this path and no isolated scanning cost. A bitmap gain is unproven. |
| Dynamic scheduling/compute SM assignment | Schedulers spend much of their traced lifetime waiting on queues. | Waiting scheduler blocks may still reserve resources, but occupancy/resource cost and safe reassignment benefit were not measured. |

The immediate conclusion is a list of places to investigate, not confirmation of how to fix them. Necessary dependency progress, short queue opportunities, instrumentation, release uncertainty and unresolved remote effects must stay distinct.

## Bounds and source provenance

One-GPU measured chain bounds are valid with fixed instrumented compute durations. For four GPUs, the exported local chain ignores remote edges and is intentionally weak; it is not the full multi-GPU critical path. Instrumented gaps do not predict uninstrumented speedups.

Raw source/trace archive: ../multigpu-20261108/multigpu-20261108-01-evidence.tar.gz. SHA256: 712344504f67b4db0273077757aa75773ca070cb4d0f673c99dbae127446f4eb. Source inspected: captured persistent_kernel.cuh dependency poll and signaling paths, round-robin scheduler, plus A100 allreduce.cuh. Assigned SM profiler library unchanged.

Actual local analysis commands:
```bash
work/plot-env/bin/python outputs/trace-attribution-20261109/analyze-traces.py
work/plot-env/bin/python outputs/trace-attribution-20261109/refine-evidence.py
work/plot-env/bin/python outputs/trace-attribution-20261109/producer-progress.py
work/plot-env/bin/python outputs/trace-attribution-20261109/package-analysis.py
```

Each of the 50 traces has an individual JSON result, refined detection/HOL examples, producer-progress result, and a row in per-trace-attribution.csv. Compressed mapped arrays and captured graphs stay local; the compact ZIP carries tables, checks, figures, code and this explanation.

## Ready producer timing refinement

`ready-producer-delays.py` measures each unique selected producer once when it is definitely locally ready, not yet in timed task execution, and at least one consumer is polling for its output. Four-GPU mean per-trace median/P95 readiness-to-execution intervals are 1.9216/2.960 us (short) and 1.8496/2.8656 us (long). Across-trace maxima are18.016/14.624 us. These include own dependency checks, block barrier and runtime/profiler gaps. They are not pure queue residence. Mean shares definitely ready before their own poll begins are3.6277%/3.6077%; this is conservative readiness classification, not proof of no earlier actual readiness in other cases. The exact enqueue/dequeue timestamps needed for queue-only attribution are absent.

The1.855667/4.346789 normalized consumer-worker ms are distinct from individual producer dwell. The former sums simultaneous consumer waiting and divides by96. No latency gain is asserted. `ready-producer-delay-summary.json` and individual *-ready-producer-delays.json files retain the values.

The poster’s queue example uses short/rank1/trial3/iteration5/worker76. Send task3054 is blocked while send task3150 is definitely ready for2.528us. This is actual same-queue head blocking, distinct from generic ready-to-execution intervals. `plot-queue-example.py` generates the zoom. Hatched regions mean ready but unstarted, yellow is polling, blue is sending, and gaps include barrier/runtime transitions.

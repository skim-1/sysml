# Polling and completion-signaling hill climb

The repeated test has **not established a speedup**. Skipping the sleep after a successful readiness check looked better in screening, but its advantage was small and inconsistent across independent processes. Keep FIFO as the performance reference.

## What changed

All variants retain FIFO task order, the local-producer readiness fix and two communication buffers. They use Qwen3-8B, four A100s, batch 1, a formatted 115-token prompt, three generated tokens, 100 logical workers and eight scheduler CTAs. Attention and GEMM implementations are unchanged.

- **Skip successful sleep:** originally, the polling loop sleeps even immediately after reading a counter that satisfies the dependency. The candidate sleeps only after unsuccessful reads. It retains acquire loads, backoff while blocked and the block barrier.
- **Completion fast path:** prelaunched tasks with empty completion events still increment their release-ordered counters, but skip unused dispatch bookkeeping. BEGIN/END controls and remote NVSHMEM signals keep the original path. Host validation rejects unsupported event graphs.
- **Both:** combine those changes.

The reference provisionally retains stable compute placement from the preceding experiment. Fresh original-FIFO controls bracket this round to check against that choice. See [earlier experiments and profiler analysis](EXPERIMENTS.md).

## Method and results

Job `61815374` runs on one four-A100 Perlmutter node. Each uninstrumented process has 10 warmups and 20 measured invocations. A sample is the maximum CUDA-event invocation time across the four ranks; rank timings are not independent samples. Final tensor snapshots are copied after timing.

| Screen, one process each | Median ms |
|---|---:|
| Reference | 155.442 |
| Skip successful sleep | 154.605 |
| Completion fast path | 155.861 |
| Both | 156.483 |

The fastest numerically valid alternative advanced to **new processes**, interleaved reference/candidate/candidate/reference/reference/candidate/candidate/reference. Screening samples are excluded from this confirmation comparison.

| Holdout | Four independent process medians, ms | Median of process medians |
|---|---|---:|
| Reference | 155.457, 155.503, 155.415, 156.841 | 155.480 |
| Skip successful sleep | 154.519, 155.796, 155.758, 154.451 | 155.138 |

The median difference is 0.342 ms, about 0.22% lower latency. Two candidate processes are slower than three reference processes. This evidence does not establish a reliable benefit. Original FIFO measured 155.387 ms at the start and 155.094 ms at the end, also overlapping these results. Neither screening nor the favorable median alone justifies a speedup claim.

## Correctness and limits

The completed uninstrumented runs comprise 420 calls, including warmups, across 14 processes: 1,680 rank-trial checks. All passed generated-token agreement, final attention/MLP reduction checks, partial argmax and event-counter checks. The compared final active-row logits, RMSNorm, attention-reduction and MLP outputs match the reference element-for-element. This tests the measured workload, not every model or execution schedule.

The assigned SM-profiler runs and their accounting are collected separately from these uninstrumented timings. Instrumented gaps include necessary dependency chains and profiler cost; they are not recoverable scheduler time or a predicted speedup. Raw profile durations should not be compared directly with the approximately 155 ms uninstrumented results.

| Assigned profiler, four-rank mean | Reference | Skip successful sleep |
|---|---:|---:|
| Actor span, wall ms | 223.112 | 223.972 |
| Timed task work / 100 workers, ms | 80.554 | 79.960 |
| Span minus work bound, ms | 142.558 | 144.012 |
| Dependency poll, ms per worker | 117.770 | 119.867 |
| Block barrier, ms per worker | 1.852 | 1.832 |
| Completion signaling, ms per worker | 5.495 | 5.364 |
| Queue/load, ms per worker | 1.951 | 1.922 |

These single instrumented invocations do not show a smaller polling category or work-bound gap. Removing one successful-check sleep does not guarantee a lower total poll duration: that duration also depends on when producers finish. Most polling is still waiting for producer dependencies; the profile does not establish how much is avoidable detection delay.

![All measured invocation latencies](latency-trials.png)

Each dot is one invocation, and each black tick is its process median. Compare the holdout rows to assess repeatability; the four screening rows selected the candidate and are not confirmation samples.

![Per-block worker timelines](worker-timelines.png)

Each row is a worker block. Yellow is dependency polling, green is timed computation and blue is timed communication. This full-run view samples every 50 µs, so short events can disappear. Each GPU uses its own time origin; the plot does not align remote sends and receives across GPUs.

![Exact-range zoom](worker-zoom.png)

The zoom uses exact recorded intervals, rather than samples, for GPU 0's first 500 µs. At the start, one embedding task produces inputs for the following RMSNorm tasks. Later stages include narrow attention-task waves. Workers waiting for those results cannot execute their consumers early. The plot shows the dependency structure, but does not by itself establish whether other compatible ready work was available.

## Files and exact runs

- `run-poll-fast-v3.sh`: exact submitted script, commands, flags, prompt, warmups, repeats and profile settings. Earlier v1/v2 submissions were canceled before execution; v3 uses rendezvous ports below the node's ephemeral-port range.
- `add-ready-sleep.py`, `add-fast-signals.py`: opt-in prototype changes, compile flags and compiled-cache compatibility checks.
- `candidate-preview/`: preview applied against the working repository; it does not replace the main source.
- `check-optimization-metadata.py`: 24 invalid-option/cache-compatibility checks against the actual preview functions; all pass.
- `signal-control-check.json`: CPU protocol replay preserves 2,036,396 counter updates and all 136 control events over four ranks and 17 graph passes. This is not a CUDA memory-model proof.
- `latency-summary.json`, `correctness-analysis.json`: measured timing samples and individual correctness results.
- `confirmation-summary.json`: independent-process medians and adjacent-pair comparisons; two of four pairs favor each side.
- `compact-evidence.tar.gz`: local raw trial records, configuration records, process logs and sampled timelines.
- `profile-ranges.tar.gz`: locally downloaded exact profiler CSV ranges and matching compiled task graphs/metadata, approximately 249 MB compressed. The much larger native profiler JSON exports remain remote.
- `executed-source-overlay.tar.gz`, `source-sha256.json`: frozen executed source and hashes. The assigned profiler is verified unchanged at commit `71fb1c1629ded75ada34422951f264aa2f3a0832`.
- `make-figures.py`: regenerates scientific plots and timing CSV from retained evidence.

The frozen executed source, compiled kernels, raw traces and binary tensor snapshots remain at `/pscratch/sd/r/rb895/team24-mpk/runs/polling-hillclimb-20261122-17`. The next round isolates the polling change from stable placement, finishes the static scheduler-count sweep, and tests GPU-scope polling for local-only dependencies.

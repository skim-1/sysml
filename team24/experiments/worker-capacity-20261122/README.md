# Scheduler resource allocation with an unchanged task graph

The most promising screen was **FIFO with 106 compute workers and 2 scheduler blocks**, compared with 100 workers and 8 schedulers. Initial holdouts measured a 0.83% lower median, with overlapping process ranges. The separate [randomized confirmation](../worker-capacity-validation-20261123/README.md) determines whether that small advantage repeats. Dynamic role lending remained slower.

## What we changed and why

Earlier lending experiments kept the maximum compute pool at 100 workers. They tested role-switching cost, but could not provide more compute capacity than the 100-worker FIFO reference. This round holds the physical budget at 108 blocks and tests genuinely larger compute pools.

The demo previously tied the number of LM-head tiles to the number of workers. We added `--lm-head-partitions 100` so the same 100 LM-head tiles and partial-argmax tasks can run on different worker pools. This changes task ownership while keeping task computation fixed. Attention, GEMM implementations, weights, tensor shapes and dependency events are unchanged across the compared graphs. Exact comparison passed for **60 rank/configuration graphs**, including the profiled runs.

| Configuration | Initial compute workers | Peak compute workers | Scheduler blocks initially | Blocks lent to compute | Physical blocks |
|---|---:|---:|---:|---:|---:|
| Reference FIFO | 100 | 100 | 8 | 0 | 108 |
| FIFO 104 | 104 | 104 | 4 | 0 | 108 |
| FIFO 106 | 106 | 106 | 2 | 0 | 108 |
| Dynamic 104 | 100 | 104 | 8 | 4 | 108 |
| Dynamic 102 | 100 | 102 | 8 | 2 | 108 |

There are four GPUs throughout. These worker counts refer to persistent thread blocks on each GPU, not numbers of GPUs. Static FIFO allocation is a configuration change; it is not dynamic reassignment. Dynamic lending is the implemented role-switching alternative.

## How we ran it

Job `61817259` completed successfully on four A100s. Workload: Qwen3-8B, batch 1, formatted prompt length 115, three generated tokens, 17 graph passes, two communication buffers and the local-producer readiness fix in every configuration. Prompt text: `"Explain how a GPU executes tasks. " * 12`.

Each screening process used 10 warmups and 30 measured invocations. Each timing sample is the maximum CUDA-event invocation duration across the four ranks. The invocation includes prompt processing and generation; it is not a single transformer-layer latency. Host final-tensor copies occur after timing. GPU-rank times from one invocation are not independent samples.

| Screen, one process per configuration | Median invocation ms |
|---|---:|
| Reference FIFO, 100 workers / 8 schedulers | 156.390 |
| FIFO, 104 / 4 | 155.795 |
| FIFO, 106 / 2 | 155.558 |
| Dynamic, peak 104 / 8 initial schedulers / 4 lenders | 171.728 |
| Dynamic, peak 102 / 8 initial schedulers / 2 lenders | 172.303 |

The fastest numerically valid candidate, FIFO 106/2, advanced to eight fresh processes interleaved reference/candidate/candidate/reference/reference/candidate/candidate/reference. Screening samples were excluded from that comparison.

| Holdout | Independent process medians, ms | Median of process medians |
|---|---|---:|
| FIFO 100/8 | 156.857, 156.410, 155.528, 155.366 | 155.969 |
| FIFO 106/2 | 154.758, 154.329, 154.588, 157.127 | 154.673 |

The median reduction is 1.296 ms, or 0.83%. Three adjacent pairs favor the candidate and one favors the reference. This is a small, variable result, not proof of a general improvement. A new fixed-size, randomized eight-pair validation was prepared before examining its data.

All 2,088 captured rank-trials passed token agreement, event counters, partial argmax, final reduction consistency, and element-for-element comparison of final active-row logits, RMSNorm, attention-reduction and MLP outputs. This establishes correctness on the tested workload, not every graph or possible execution.

![Screening and holdout measurements](latency-trials.png)

## What the assigned profiler explains

We used the unmodified `leepoly/sm-profiler`, commit `71fb1c1629ded75ada34422951f264aa2f3a0832`. Each profiled configuration has one instrumented invocation on four ranks. Worker ranges distinguish queue/load, dependency polling, the block barrier, compute tasks, communication tasks and completion signaling. A nested marker measures the local-input guard before reductions; it must not be added again to the parent polling total.

The following are nested bounds with the measured task durations held fixed. Unmeasured dispatch, signaling and transport costs are relaxed to zero. Cross-GPU dependency edges are included; computing path durations does not require aligning absolute GPU timestamps.

| Instrumented quantity, ms | FIFO 100/8 | FIFO 106/2 |
|---|---:|---:|
| Pooled task work / total nominal workers | 79.152 | 76.902 |
| Cross-GPU data-dependency chain bound | 159.532 | 163.945 |
| Bound after adding observed worker FIFO order | 171.865 | 175.098 |
| Additional bound from fixed queue ownership/order | 12.333 | 11.153 |
| Maximum individual-rank actor duration | 220.739 | 223.427 |

The work-only bound assumes tasks can be spread perfectly across the workers. The data-dependency bound also accounts for tasks that must run in sequence. The FIFO bound adds the fact that a worker must finish its earlier assigned tasks first, even if another task elsewhere is ready. These are lower bounds, not three separate measured overhead categories. The maximum rank duration is not an exactly clock-aligned global span.

![Nested work, dependency and FIFO bounds](nested-bounds.png)

Fixed queues therefore add ordering constraints in these traces. That makes work redistribution worth investigating, but the additional 11–12 ms is **not a promised work-stealing speedup**. Moving tasks has ownership, readiness and switching costs, and task durations can change with the schedule.

To isolate assignment from changing task timings, we also replayed both queue mappings using identical durations. With reference-profile durations, the 106-worker mapping's FIFO bound was 0.184 ms worse. With candidate-profile durations, it was 1.198 ms better. This does not establish a large or consistent mechanism for the small uninstrumented timing difference.

![Per-worker phase accounting](worker-phase-accounting.png)

Polling means a worker checks whether required producer outputs have been signaled. Some producers are still computing; some are themselves waiting for earlier inputs; some are ready but have not started. A consumer cannot run correctly without those outputs. A scheduling policy can change who gets a worker and when, but cannot remove the computation required by the task graph.

The analysis brackets local readiness between the latest producer signaling-start and the latest signaling-end. It reports bounds on how long a consumer keeps polling afterward. These bounds include profiler cost. Ready-to-start intervals also include earlier worker work, polling and barriers, so they are not isolated queue dwell. Summed consumer stalls count concurrent consumers and are not serial wall time or recoverable latency. Remote poll overlap remains unresolved without clock constraints.

FIFO executes no readiness scan in this experiment. Counter polling is different from scanning the ready-first task buffer. Queue/load time is also not a direct measurement of ready-to-dispatch scheduler latency. We retain those distinctions rather than assigning the whole residual to the scheduler.

![Worker timelines on all four GPUs](worker-timelines.png)

Each row is one worker block. Green is inside a compute timer, not a guarantee that all arithmetic units are busy. Yellow is dependency polling; blue is a communication task. Each rank uses its own time origin. The full view samples every 50 µs; exact ranges remain in the profiler CSVs.

## Code and evidence

The working repository now includes the configuration change and a CPU regression:

- `work/mirage/demo/qwen3/demo.py`: optional fixed head partition count, compatible buffer shapes/grids, alignment and mode validation, and output metadata.
- `work/mirage/python/mirage/mpk/persistent_kernel.py`: save the head count and reject incompatible cached graphs.

Defaults retain the old worker-dependent partitioning. The explicit override is restricted to greedy, non-speculative decoding. Local configuration/cache checks, the existing local-readiness regression, Python compilation and whitespace checks pass. No attention/GEMM implementation file was edited. `tests/check_fixed_head_partitions.py` checks the actual configuration and cache-validation code. `head-partitions.patch` isolates the source changes and regression; `before-head-partitions.tar.gz` backs up the two files before it.

`latency-summary.json`, `correctness-analysis.json` and `identical-task-graphs.json` contain the actual run results. `wait-causes-and-global-bounds.json` contains per-rank wait analysis and both chain bounds. The global and FIFO chain task CSVs identify rank, iteration, task ID and worker for each selected chain. `fixed-duration-queue-comparison.json` contains the controlled-duration replay.

`compact-evidence.tar.gz` retains raw trial records, logs, metadata, chain CSVs and sampled timelines. Full profiler CSV/native JSON, compiled kernels and tensor snapshots remain under `/pscratch/sd/r/rb895/team24-mpk/runs/worker-capacity-20261122-20`. The frozen executed source is in `executed-source-overlay.tar.gz`, with hashes in `source-sha256.json`.

## Appendix: executed commands

The exact submitted GPU commands, environment flags, prompt and ordering are preserved in `run-capacity.sh`. Submission:

```sh
sbatch --dependency=afterany:61817099 run-capacity.sh
```

The source configuration and cache checks ran before submission. Normal GPU measurements and assigned-profiler runs are separate in the script. The task graph was compared exactly before selection and again after profiling. Analysis scripts are saved alongside this report; `check-bound-analysis.py` tests the actual DAG/FIFO dynamic program against five known-answer cases.

All measurements here concern one dense model, one prompt length, one batch and four GPUs. See [earlier experiments](../polling-hillclimb-20261122/EXPERIMENTS.md) for the preceding scheduler-count, publication and stable-placement tests. This report does not claim completion of the full two-model, one-/four-GPU project matrix.

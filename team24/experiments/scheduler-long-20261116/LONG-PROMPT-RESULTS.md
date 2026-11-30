# Longer-prompt test: what happened and why

The unchanged combined policy was **17.23% slower than FIFO** on our 115-token prompt. Increasing prompt length did not remove the regression in this test. We ran only FIFO and the combined ready-first, cached-bitmap, producer-priority policy. No policy code was changed for this experiment.

## What we ran

Qwen3-8B on one A100-SXM4-40GB, batch 1, with three generated tokens. The prompt was `Explain how a GPU executes tasks. ` repeated 12 times, giving 115 tokens after chat formatting. The maximum input chunk remained eight tokens. Each policy had a separate build, one warm-up and five consecutive measured trials. The allocation was a shared-node GPU on `nid001941`.

CUDA events measured invocation latency without profiling. We separately collected five assigned leepoly/sm-profiler traces for each policy. All generated-token checks passed. This is not a full tensor/logit numerical validation.

## Actual latency

| Policy | Average invocation (ms) | Five-trial range (ms) |
| --- | ---: | ---: |
| FIFO | 246.523 | 246.480–246.591 |
| Combined policy | 288.992 | 288.926–289.097 |

The combined policy added **42.469 ms**, or **17.23%** latency.

![Long-prompt latency](long-policy-latency.png)

## Why the readiness/selection category grew

There are two separate effects.

**First, the timer moved.** FIFO waits for the next task's inputs inside the dependency-poll timer. The new worker waits for a ready candidate inside the selection timer, before entering the original poll. Much of the old waiting therefore appears under a new name. A large selection timer does not mean all that time was added overhead.

**Second, the prototype does extra work.** FIFO checks one queued task. Our implementation can scan up to the buffered window's capacity, repeatedly checking blocked candidates, loading task priorities, choosing a ready task and synchronizing the block. It then retains the original selected-task dependency check for memory ordering. Several candidates can also share a dependency event, leading to repeated checks of the same counter.

The bitmap is a cache populated by these checks. Producers do not directly publish ready bits. It therefore does not yet implement the stronger producer-updated bitmap suggested by the assignment, which aims to replace repeated scanning.

The source establishes these extra operations. The measurements show a regression consistent with those costs outweighing any scheduling benefit. They do **not** isolate scan cost, priority cost, backoff, or additional waiting caused by a changed execution order. We should keep those distinctions in any report.

## What the assigned profiler measured

These are summed worker-phase durations divided by 96, averaged over five traces. They are worker-time accounting quantities, not separate serial wall-time penalties. Instrumented times differ from the uninstrumented latency table above.

| Instrumented category | FIFO (ms/worker) | Combined (ms/worker) |
| --- | ---: | ---: |
| Compute tasks | 167.962 | 159.819 |
| Original dependency poll | 87.856 | 3.431 |
| New ready selection and waiting | 0.000 | 137.375 |
| Poll + selection/wait subtotal | 87.856 | 140.807 |
| Recorded actor span (ms) | 267.953 | 315.566 |

The poll/selection/wait group increased by **52.950 ms/worker**. Measured compute-task time decreased, so the regression is not explained by longer compute-task timer durations. The instrumented actor span increased by **47.613 ms**. The selection timer still mixes necessary waiting with checking and selection costs.

![Long-prompt phases](long-worker-phases.png)

## Why the longer prompt did not solve it

We kept the input chunk size fixed. Both generated graphs contain 14,314 compute tasks per graph and have identical task-type/dependency/trigger structure. More input tokens therefore require more graph work rather than automatically increasing the useful work available to each scheduling decision. Attention context and task durations can still change.

The recorded compute-range counts match seven complete graph passes for the short prompt and 17 for this longer prompt: 100,198 versus 243,338 compute-task ranges. Each of the 10 long traces has the count expected for 17 passes. This is a count consistency check, not an independent task-ID exactly-once proof. The graph-start instant marker is request-level and must not be counted as one marker per pass.

| Existing short result versus new long result | 36 input tokens | 115 input tokens |
| --- | ---: | ---: |
| FIFO latency (ms) | 98.334 | 246.523 |
| Combined latency (ms) | 116.180 | 288.992 |
| Added latency (ms) | 17.846 | 42.469 |
| Relative increase | 18.15% | 17.23% |
| Graph passes inferred from compute counts | 7 | 17 |
| Added invocation latency / graph pass (ms) | 2.549 | 2.498 |

The approximately 2.5 ms added latency per graph pass is consistent with a repeating cost, rather than a one-time startup cost. The small change in percentage does not establish a general prompt-length trend. This experiment covers only these two lengths, with one build per policy and a shared-node allocation.

A longer prompt could reduce a scheduler's relative cost if it creates more useful computation per scheduling decision. That did not remove the penalty here. We should keep this 115-token workload fixed while investigating cheaper readiness handling, rather than assume increasing prompt length will fix the implementation.

## Evidence and reproduction

Job **61426003** completed with exit code 0. All 20 measured invocations (two policies, two profiling modes, five trials) matched generated token IDs. All 10 assigned-profiler traces passed capacity, 96-worker-lifetime, interval containment and phase nonoverlap checks. No new four-GPU policy run was performed.

Remote directory: `/pscratch/sd/r/rb895/team24-mpk/runs/queue-long-20261116-01`.

- `uninstrumented/{fifo,ready_priority}/output.json`: all raw latency trials and token outputs.
- `profiled/{fifo,ready_priority}/assigned.trial-00.csv` through `assigned.trial-04.csv`: raw assigned-profiler ranges, with matching validation JSON.
- `long-analysis.json`: all per-trial accounting and aggregate results.
- `task-graph-comparison.json` and `graph-repetition-comparison.json`: topology hashes and range-count comparisons.
- `run-long.sh`: actual batch script. Each `run.log` preserves the complete build command; compiled directories preserve generated CUDA and task graphs.
- `analyze-long.py`: streaming analysis. The full source snapshot and raw evidence are archived alongside the run.

Commands used:

```bash
sbatch run-long.sh
python3 analyze-long.py /pscratch/sd/r/rb895/team24-mpk/runs/queue-long-20261116-01 \
  --short /pscratch/sd/r/rb895/team24-mpk/runs/queue-policy-20261116-01/gpu-analysis.json
```

[Raw evidence archive](long-policy-evidence.tar.gz). SHA-256: `8b9d61f9ee72cb1298a154a17c3ee5892d3632b10221652e88b49e90429fd789`.

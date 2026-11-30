# Team 24: assigned SM-profiler experiment

Chosen scope: **MPK — scheduler overheads in a dense-model megakernel**.

This experiment uses `leepoly/sm-profiler` at commit
`71fb1c1629ded75ada34422951f264aa2f3a0832`, without changing that library.
MPK has added calls to its CUDA start/end/instant API. Its original recorder
is disabled in the assigned-profiler run. Python allocates buffers using the
assigned package and preserves its original worker and scheduler JSON exports.

## Method

Qwen3-8B, one A100, one request, a 36-token chat-formatted prompt, and three
generated tokens. The baseline and profiled process each perform one warmup
and three measured runs on the same allocated GPU. CUDA events measure the
whole MPK invocation. The final profiled trial supplies the detailed trace.
Output token equality checks repeatability; three tokens do not establish full
model correctness or whether its eventual arithmetic answer is correct.

Workers: one recording thread per block. Schedulers: one recording thread per
active warp. Separate buffers avoid collisions between their kernel grids.
The CUDA profiler records actual SM IDs and full-width global timer values.

The adapter creates `assigned.csv` and `assigned.combined.json` using the
assigned decoder. The combined file keeps both actors on a common timestamp
origin. Open it with **https://ui.perfetto.dev → Open trace file**. Each SM is
a process; each worker block or scheduler warp is a timeline row. Zoom in to
see compute, queue/load, dependency wait/barrier, and signaling intervals.
These files come from actual CUDA events, not illustrative data.

## Calculations

`W` is the sum of worker compute-event durations. `P=96` worker blocks.
The work lower bound is `W/P`. The recorded actor span runs from the first
worker/scheduler lifetime timestamp to the last lifetime endpoint. It excludes
launch/exit instructions outside the instrumentation and must not be described
as an exact Nsight kernel duration. CUDA-event invocation latency is separate.

Divide each disjoint worker phase sum by 96 to express it in milliseconds on
the same scale as `W/P`. Subtract all these normalized sums from the actor span
to obtain unclassified time. Scheduler warp intervals overlap worker intervals;
do not add them to the worker-time accounting. Scheduler preparation is nested
inside scheduler event processing and must not be counted twice.

Waiting is not automatically scheduler overhead. Tasks can wait for necessary
dependencies. These phase timers do not measure exact readiness-to-start
latency or identify the graph critical path. Historical task-ID recorder data
in `../repeat-study` is separate and must not be relabeled as assigned data.

## Assignment status

This is the first one-model, one-GPU baseline experiment. The full project also
requires additional model sizes, batch sizes and GPU counts, stronger causal
attribution, and implementation/evaluation of at least one scheduler policy.
An alternative scheduler has not been implemented by this integration.

## Files and commands

`run-assigned.sh` contains the actual remote build/run commands. `session.log`
records the allocation and commands; `baseline.json` and `profiled.json` retain
the measured latencies and token IDs. `assigned.validation.json` records buffer
capacity and observed SM IDs. `mpk-integration.patch` records tracked MPK edits;
the separate integration-source folder includes new untracked adapter files.
`analyze.py` reads only the assigned CSV to produce `analysis.json` and the
worker/scheduler plot. Run locally from the project root:

```bash
work/plot-env/bin/python outputs/assigned-sm-study/analyze.py
```

## Follow-up: task identities, readiness bounds, and critical path

`analyze_dependencies.py` replays the captured scheduler's fixed queue policy.
For this graph there is one EVENT_LAUNCH_DEPENDENT_TASKS event covering tasks
2–14315, empty internal events, and graph-end/termination events. It mirrors
persistent `next_worker` rotation, including begin-graph enqueues, for 48
schedulers owning two workers each. All seven observed graph-start worker IDs,
per-worker FIFO task counts, all 100,198 compute types, producer counts, and
predecessor timestamp ordering must match. Task identities are reconstructed,
not directly logged; these checks do not make this method valid for arbitrary
MPK policies or multi-GPU graphs.

A task's dependency counter is certainly released after every producer's
completion-signaling interval ends. It cannot be released before every
producer has entered its signaling interval. These yield conservative lower
and upper readiness timestamps; no exact post-atomic marker is invented.
The parser matches each compute event with its immediately adjacent dependency
and completion-signaling phases on the same worker.

We sweep guaranteed-ready, unstarted tasks against worker wait phases that
are *definitely not ready yet* (ending at the last producer's signaling-start
bound). Thus the latter category excludes waiting after a dependency release
that may merely be a block barrier. Root tasks are excluded from backlog
statistics because graph admission/dispatch is not captured as exact readiness.
At the selected snapshots we separately check for pending released root tasks.

At 16.0 and 20.0 ms there are zero possibly-ready unstarted nonroot tasks and
zero pending root tasks in a released iteration. Thus the 88 and 32 waiting
workers, respectively, do not have another ready task in this captured workload.
Elsewhere, guaranteed-ready work and definitely-blocked workers coexist for
5.765280 ms total, over 1,535 continuous windows (median 1.888 us, maximum
17.600 us). This is evidence of short coexistence intervals, not 5.765 ms of
recoverable latency. Workers are already committed to tasks; a policy change
would need to avoid that commitment or support safe reassignment, with costs.

The measured-duration critical paths sum to 97.015616 ms across seven verified
sequential executions. The tighter bound is max(68.104711,97.015616) ms; the
recorded actor span exceeds it by 8.153248 ms. This assumes fixed observed task
durations and the observed sequential graph structure. It is neither a measured
scheduler tax nor a speedup prediction.

`dependency-analysis.json` retains validation, paths and overlap statistics;
`mapped-compute-tasks.csv` retains reconstructed IDs and measured phases;
`task-readiness.csv` retains per-task readiness bounds and start times.
`plot_dependencies.py` generates the new figure. Actual local commands:

```bash
python3 outputs/assigned-sm-study/analyze_dependencies.py \
  > outputs/assigned-sm-study/dependency-analysis-console.txt
work/plot-env/bin/python outputs/assigned-sm-study/plot_dependencies.py
```

No additional GPU run or profiler-library change was needed for this analysis.

### Task skew at the highlighted gate

`analyze_task_skew.py` checks the eight attention producers of event 12.
In iteration 2 (the 16.0 ms snapshot), tasks 107–114 all have the same task type,
variant and request ID. Measured compute durations range from 85.216 to 88.288
microseconds; compute finishes span 0.480 microseconds. This group has no large
finish-time outlier. It does not establish that skew is absent in every group;
completion spread combines differences in starts and durations. `task-skew.json`
retains all seven iterations. Actual command:

```bash
python3 outputs/assigned-sm-study/analyze_task_skew.py \
  > outputs/assigned-sm-study/task-skew-console.txt
```

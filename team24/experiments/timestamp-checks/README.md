# Additional timestamp checks (existing data, no new GPU runs)

Input: all ten CSV traces and validated mapped task/readiness files from
`outputs/assigned-sm-followup`. Use the previously linked short and long raw
archives plus the analysis/source archive to restore that folder.

Command, from the project root:

```bash
python3 outputs/timestamp-checks/check_timestamps.py \
  > outputs/timestamp-checks/analysis-console.txt
work/plot-env/bin/python outputs/timestamp-checks/plot_table.py
```

For each attention gate in every layer and graph iteration, select the midpoint
of the common overlap of all eight attention compute intervals. All 4,320
stages had a common overlap. At every selected time: exactly eight workers
compute, 64 poll for attention outputs, eight poll for projected outputs and
16 poll for normalized outputs. Those 88 assigned heads are definitely blocked
under the producer signaling-start lower bound. No other nonroot task is even
possibly ready and unstarted under the readiness bounds. The iteration's root
embedding task has already completed.

This is stage-based systematic sampling, not a random or exhaustive sample of
elapsed wall time. It cannot establish that attention explains every wait or
is the dominant total-latency bottleneck. Contrasts in short trial 5 include
embedding (1 compute/95 polling), attention projection (64/32), and a selected
interval with all 96 workers in matrix multiplication (96/0).

`attention-snapshots.csv` contains every checkpoint. `selected-snapshots.csv`
contains the seven examples shown in the document. CSV layer IDs are 0-based;
the figure displays layers 1–36. Time is relative to each trial's first recorded
actor. Counts are current worker assignments, not the total tile count of later
stages. Task IDs come from the existing fixed-queue reconstruction.

The JSON also records the union of compute intervals for attention tasks. Those
intervals include at least one attention producer executing; they are not a
measurement of worker waiting caused solely by attention. No new profiler calls,
GPU executions, scheduling changes or policy speedups are claimed here.

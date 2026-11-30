import json
from pathlib import Path
p=Path(__file__).resolve().parent;s=json.loads((p/'summary.json').read_text());t=s['task_trace']
text='''# Repeated MPK measurements and task-aware CSV analysis — November 5, 2026

## What to understand first
The short inference normally takes about 98 ms. Workers and the scheduler run
concurrently. Many workers spend part of their lifetime waiting for earlier
operations. That waiting is not the same thing as scheduler overhead.

## Repeated timings
One warmup was excluded in each process. Request admission, page state, and steps
were reset before every trial, outside timing. The model stays loaded and compiled.
The workload is Qwen3-8B, one request, 36 input tokens, 3 output tokens, one A100.
Timing covers prefill plus decode; it is not decode TPOT.

| Mode | Measured trials | Mean ms | Sample standard deviation ms |
|---|---:|---:|---:|
'''
for k,r in s['modes'].items():text+=f"| {k} | {r['measured_runs']} | {r['mean_ms']:.6f} | {r['sample_stdev_ms']:.6f} |\n"
text+='''
Baseline and Nsight ran on nid001161 (job 60861987). Instrumentation and the
PyTorch reference ran on nid001081 (job 60862229). Instrumented timings should not
be used to estimate tracing cost precisely across those two GPUs. Baseline vs
Nsight differ by about 0.10% in this small same-GPU experiment; this is descriptive.
All warmup and measured output IDs matched [151667, 198, 32313]. The demo's separate
PyTorch execution produced the same three greedy IDs. This short check does not
establish full-model numerical correctness or long-generation correctness.

## CSV accounting of the final instrumented trial
'''
for k in ['observed_span_ms','work_over_96_ms','gap_ms','wait_and_barrier_over_96_ms','remaining_unclassified_over_96_ms','sequential_iteration_critical_path_ms','span_minus_dependency_bound_ms']:text+=f"- {k}: {t[k]:.6f}\n"
text+='''
Compute occupancy over the observed window is 68.4879%. The summed compute work is
6,613,005,408 ns across all 96 workers. Dividing aggregate worker time by 96 gives
68.885473 ms. The recorded wait-plus-barrier phase contributes 29.257187 ms after
the same normalization, leaving 2.437788 ms unclassified. These three quantities
sum to the 100.580448 ms trace span. The wait phase includes polling, the block
barrier, and recorder costs. Unclassified time includes queue idle, bookkeeping,
and boundary effects. These are accounting categories, not a pure scheduler tax.

The graph's longest measured dependency chain, summed across its seven sequential
iterations, is 96.848928 ms. The tighter fixed-weight lower bound is therefore
max(68.885473, 96.848928) = 96.848928 ms. Just 3.731520 ms of the observed span lies
above that dependency-aware bound. It is not a predicted achievable speedup:
measured task durations can change with contention, tracing, and scheduling.
Do not add the critical-path number to the waiting number; they describe the same
execution in different ways.

At 74.600 ms in this trace, worker 1 computes embedding (task 2, iteration 6).
Eight workers wait on dependency event 2 before RMS normalization; 87 wait on
event 3 before linear work. This directly demonstrates a chain of waiting workers.
The zoom selects the longest interval with at most eight workers doing compute;
its exact selection window is in zoom-window.json. It is an illustrative interval,
not a claim that embedding explains the entire gap.

## What was instrumented
Each worker logs graph task ID, iteration ID, and dependency event before the
wait. Event 205 brackets dependency polling plus the subsequent block barrier.
The existing compute interval starts afterward. Event 206 records when a worker
observes that its completion-counter update has satisfied an event. The 16 MiB
study recorder is bounded and marks overflow; the exporter rejects an overflow.
Only the final measured trial is exported, and the buffer is cleared before each
trial so records from separate trials cannot mix. All analysis is direct CSV or
Nsight-export analysis; no desktop automation was used for these new runs.

The observed readiness marker follows the atomic counter update, so another
worker can start before the marker is written. There are 14,451 negative
ready-marker-to-compute differences among 100,191 observations. Do not interpret
that distribution as exact scheduler latency. Bracket the atomic update or add
scheduler enqueue/dispatch records before attempting that finer attribution.

## Validation and limits
The exporter paired all begins/ends. Analysis checked unique (iteration, task ID)
pairs, matching task types, complete 14,314-task coverage in each of 7 iterations,
non-overlapping worker compute/wait phases, matching graph producer counts,
all measured dependency orderings, and non-overlapping graph iterations.
The parser also passed a synthetic metadata/wait/compute/readiness round-trip.
Nsight contains 5 prepare, 5 worker, and 5 scheduler kernels. It also contains
4 between-trial init kernels and 15 device-to-host copies used by output checks;
these are outside per-inference CUDA-event timing. Its warnings still say some
CUDA/NVTX events may not have been collected, so expected-pair validation does
not establish exhaustive trace completeness.

This is an extended MPK built-in recorder, not the separate assigned sm-profiler.
That integration, precise scheduler latency, more batch/model sizes, multi-GPU
runs, and a new scheduling policy remain project work.

## Reproduce the saved analysis (Mac Terminal)
```bash
# Terminal 2: enter this extracted repeat-study directory.
python3 analyze_study.py
# Terminal 2: requires matplotlib; regenerates all scientific figures.
python3 plot_study.py
```
Analyze_study.py uses only the Python standard library. The figures plot CSV
intervals directly; nothing is estimated from screenshot pixels.

## Files and actual runs
- baseline.json, nsight.json, instrumented.json: all trial samples including warmups.
- latency-trials.csv: measured latency samples used for the timing figure.
- tasks.csv: 233,080 task-aware interval/instant rows from the final instrumented run.
- worker-phases.csv: derived per-worker compute/wait intervals.
- compute-by-type.csv: aggregate compute time by operation.
- summary.json: all metrics and task IDs on each measured critical path.
- repeated-nsight.nsys-rep and .sqlite: original NVIDIA capture and export.
- nsight-gpu-trace.txt, nsight-kernel-summary.txt, nsight-api-summary.txt: NVIDIA stats.
- torch-reference.json/log: separate PyTorch-path token check; timing is not compared.
- session.log, continuation.log, baseline.log, nsight.log, instrumented.log: actual runs.
- source.patch/source-final.patch: exact study changes; source-before.patch: prior state.
- run-study.sh: actual initial script, which stopped at a stale-SQLite timestamp check.
- continue-study.sh: actual task-trace and reference continuation.
- run-study-reproduce.sh: corrected initial script using SQLite for later stats calls.
- task_graph_0.json, kernel_0.cu, environment.txt, gpu-environment.txt: run provenance.

The initial stale-export failure happened after successful baseline and Nsight
measurements. Existing SQLite data were analyzed directly, then instrumentation
continued in a second allocation. No failed measurement was substituted silently.
The remote directory is /pscratch/sd/r/rb895/team24-mpk/runs/repeat-study-20261105-01.
Both allocations have ended; no GPU job is left running for this study.
'''
(p/'README.md').write_text(text)
q=(p/'run-study.sh').read_text().replace('--report cuda_gpu_trace --format csv repeated-nsight.nsys-rep','--report cuda_gpu_trace --format csv repeated-nsight.sqlite').replace('--report cuda_api_sum --format csv repeated-nsight.nsys-rep','--report cuda_api_sum --format csv repeated-nsight.sqlite');(p/'run-study-reproduce.sh').write_text(q)

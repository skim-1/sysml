"""Write the final experiment report from completed saved measurements."""
from pathlib import Path
import json,statistics as st

root=Path(__file__).resolve().parent
read=lambda name:json.loads((root/name).read_text())
result=read('confirmation-summary.json');profiles=read('profile-accounting.json')
comparison=read('profile-comparison.json');bounds=read('wait-causes-and-global-bounds.json')
selected=result['selected_chunk_rows'];arms=result['arms']
ref=arms['reference']['median_process_median_ms'];whole=arms['whole']['median_process_median_ms'];fast=arms['fast']['median_process_median_ms']
labels={'reference':'FIFO: 100 workers + 8 scheduler blocks','whole':'Whole-pass lending: 104 peak workers','fast':f'{selected}-row lending: 104 peak workers'}
lat={r['case']:r for r in read('latency-summary.json')}
table='| Configuration | Four fresh process medians, ms | Median of process medians, ms |\n|---|---|---:|\n'
for kind in ['reference','whole','fast']:
    a=arms[kind];table+=f'| {labels[kind]} | '+', '.join(f'{x:.3f}' for x in a['process_medians_ms'])+f' | {a["median_process_median_ms"]:.3f} |\n'
startup='| Same 272 early sends, instrumented | Ready to execution: median µs | P95 µs |\n|---|---:|---:|\n'
for row in comparison['startup_summary']:
    key=row['case'].removeprefix('profile-');v=row['ready_to_compute_us_p50_p95_max']
    startup+=f'| {labels[key]} | {v[0]:.3f} | {v[1]:.3f} |\n'
bound_table='| Instrumented quantities, ms | Work / peak workers | Data chain | Data + FIFO chain | Maximum rank actor span |\n|---|---:|---:|---:|---:|\n'
for row in sorted(bounds,key=lambda r:['profile-reference','profile-whole','profile-fast'].index(r['case'])):
    key=row['case'].removeprefix('profile-')
    bound_table+=f'| {labels[key]} | {row["pooled_work_bound_ms"]:.3f} | {row["cross_gpu_dependency_chain_bound_ms"]:.3f} | {row["fixed_queue_chain_bound_ms"]:.3f} | {row["maximum_rank_actor_span_ms"]:.3f} |\n'
new_start=next(r for r in comparison['startup_summary'] if r['case']=='profile-fast')['ready_to_compute_us_p50_p95_max'][0]
old_start=next(r for r in comparison['startup_summary'] if r['case']=='profile-whole')['ready_to_compute_us_p50_p95_max'][0]
relation='longer' if fast>ref else 'shorter'
verdict='Keep FIFO as the performance baseline; this implementation does not improve it.' if fast>=ref else 'The selected implementation has a lower observed median in this allocation; further independent confirmation is needed before claiming a repeatable improvement.'
text=f'''# Chunked scheduler-to-compute lending

**Implemented and tested on four A100s.** The selected {selected}-row configuration takes **{fast:.3f} ms**, versus **{ref:.3f} ms for FIFO** and **{whole:.3f} ms for whole-pass lending**, using fresh-process comparisons. Its median latency is {100*abs(fast/ref-1):.2f}% {relation} than FIFO. {verdict}

![Screening and fresh-process comparisons](latency-results.png)

## Question and hypothesis

The [previous lending study](../dynamic-unified-20261123/README.md) found that first sends assigned to borrowed workers could be ready for about 1 ms before execution. The scheduler first published its entire assigned graph-pass portion and only then became a worker. We hypothesized that an earlier handoff would reduce that delay and might shorten the invocation. A shorter ready-to-start interval is not automatically a latency saving: other work can overlap it.

## What we implemented

With chunked lending, a scheduler publishes a bounded prefix, becomes its borrowed worker until that prefix is consumed, then resumes publication. We tested 4, 16 and 64 global round-robin rows per chunk. At 104 logical workers, those contain at most 416, 1,664 and 6,656 task slots. The whole graph has 288 rows.

Task IDs, dependencies, worker ownership and FIFO ordering stay unchanged. A new immutable endpoint is release-published for each (epoch, chunk, worker). Endpoints store position plus one, allowing zero to mean unpublished even for an empty final chunk. The original counter/NVSHMEM waits remain before execution. The selected configuration makes {17*((288+selected-1)//selected)} compute-role returns per borrowed worker over 17 passes, compared with 17 in whole-pass lending.

All experiments use 108 physical blocks per GPU. FIFO has 100 workers and eight scheduler blocks. Lending starts with 100 permanent workers and eight scheduler blocks; four scheduler blocks can later compute, giving 104 peak workers. These are blocks within each GPU; every experiment uses four GPUs.

New endpoint storage is approximately 6.8 / 1.7 / 0.47 MiB per GPU for 4 / 16 / 64-row chunks at the configured sequence-length limit. No send tasks or communication payload bytes are added. Generated tensor-task source is byte-identical to the prior lending control, and the worker function body is unchanged. Scheduler/control code, RuntimeConfig fields and endpoint initialization differ. This source equality does not mean compiler-generated instructions are identical.

## Measurement and results

Qwen3-8B, batch 1, a formatted 115-token prompt, three generated tokens, eight-token chunks, 17 graph passes, fixed LM-head partition count 100, two communication buffers and the local reduction-input readiness guard. Prompt: `"Explain how a GPU executes tasks. " * 12`.

Five screening processes use 10 warmups and 30 measurements each. Select the fastest numerically valid chunk candidate, then compare it in 12 fresh processes: four each for FIFO, whole-pass lending and selected chunks, in the fixed balanced order in `experiment-plan.json`. A sample is the maximum CUDA-event invocation time across four ranks. Each process contributes its median; ranks and repetitions inside one process are not independent process trials. Screening data are excluded from the holdouts.

{table}

Relative to whole-pass lending, selected chunks have a {abs(result['chunks_latency_reduction_percent_vs_whole']):.2f}% {'lower' if fast<whole else 'higher'} median. This is a comparison of complete implementations in one allocation. Their process ranges and the balanced-block differences are retained in `confirmation-summary.json` and `holdout-blocks.csv`. We did not include a new-helper single-phase identity control, so a small difference cannot be assigned solely to the chunk boundaries rather than other code-generation/runtime changes.

## Did earlier handoff change the targeted delay?

![Matched first-send admission delays](lender-startup.png)

{startup}

The measured median for these selected sends changes from {old_start:.3f} µs in whole-pass lending to {new_start:.3f} µs with chunks. Each arm contributes one instrumented invocation. We select the borrowed workers' first sends in each pass and match identical task IDs in the other arms. IDs are reconstructed from the unchanged deterministic FIFO queues, checked against recorded task types and producer relationships. The profiler event field itself does not directly contain task IDs.

Readiness is confirmed conservatively by all local producers' signaling ends, using clocks only within one rank. This ready-to-execution interval includes role admission, loading, checks, synchronization and profiler/runtime costs; it is not isolated queue dwell. The 272 intervals overlap across workers and must not be summed into a runtime saving. Earlier first sends need not be the tasks determining total runtime.

![Scheduler roles](scheduler-roles.png)

This chart uses native assigned-profiler JSON for GPU 0. The top row shows each scheduler block's full trace; the bottom zooms into its first 2 ms. Blue and yellow show warp-zero dispatch and queue waiting. Green marks the full CTA's borrowed-worker role, including dependency waits; it does not mean continuous arithmetic execution. Each panel has its own origin. Blank regions can contain unshown synchronization or other scheduler warps' activity.

## Worker accounting and bounds

![Worker phase accounting](worker-phase-accounting.png)

Phase sums are divided by each configuration's peak logical worker count, then averaged over four ranks. The pooled work-only lower bound is `sum of recorded task durations / (4 × peak workers per GPU)`. The dependency-chain bound also enforces tasks that must run in order. Yellow includes necessary waits for unfinished inputs. The nested local reduction guard is part of polling and is not added again. Communication and compute timers measure task ranges, not arithmetic-unit utilization. Scheduler time overlaps worker activity and must not be added as another serial wall-time cost. These instrumented measurements are separate from bare latency.

{bound_table}

The bounds retain recorded task durations, cross-rank data dependencies, local reduction-input guards and sequential pass boundaries. The FIFO bound also retains observed worker queue order. Dispatch, signaling and transport costs are relaxed to zero. The maximum rank actor span uses separate rank clocks, not a clock-aligned global span. Differences are constraints and accounting, not an additive causal breakdown or a predicted speedup. The data-plus-FIFO bound does not include the new chunk-admission edges. Full tracing itself changes execution time and code generation; we have not established that the instrumented admission delay has the same size without tracing. Sampling fewer actors/events is a useful future check before treating it as a bare-run bottleneck.

![Per-worker timelines](worker-timelines.png)

Each row represents a worker block. The sampled view uses 50 µs bins and can hide short events; exact CSV ranges and native profiler exports are retained remotely. The four GPU clocks are not aligned. Green means inside the timed compute task, not every arithmetic unit busy.

An additional fixed-duration model using the previous whole-pass trace includes the ordering imposed by finishing a borrowed prefix before publishing another group's next prefix. It adds 1.520 / 0.272 / 0.008 ms to that model's FIFO chain bound for 4 / 16 / 64-row chunks. This isolates extra ordering constraints while omitting dispatch and role-switch time; it is not a prediction of new GPU latency. Smaller chunks trade earlier admission against more handoffs and publication constraints.

## Validation, limits and retained implementation

Job **61890177** completes the planned five screens and twelve holdout processes. All {result['all_rank_trial_checks']:,} captured rank/trial records pass token, event-counter, partial-argmax, reduction-consistency and compared active-row logits/RMSNorm/attention-reduction/MLP checks against FIFO. This is reference agreement, not independent full-model PyTorch verification. All {result['exact_graph_comparisons']} exact rank/configuration graph comparisons pass. Role-return counts and borrowed-task cursors are checked separately.

Before submission, the actual C++ handoff helper passed CPU atomic/barrier-mock tests with asynchronous CTA phases for all chunk sizes, 17 epochs and a separate empty-last-prefix case. The captured four-rank graph passed 896,832 dependency-edge checks, including 18,432 local reduction guards: required producers lie within the task's logical prefix or earlier prefixes. Publication is asynchronous; another partition may still be publishing that prefix. Data, FIFO and phase-publication edges advance in task-ID order, supporting progress rather than requiring a global chunk barrier. These tests support progress and cursor consistency, not CUDA memory-order or arithmetic correctness. The generated rank-zero CUDA source also passed an sm_80 compile-only preflight without a GPU.

The assigned `leepoly/sm-profiler` remains unmodified at commit `71fb1c1629ded75ada34422951f264aa2f3a0832`. Raw profiler CSV hashes, native scheduler JSON, per-block timelines, executed source and actual library paths/hashes are retained. Compiler resource allocations and static instruction counts are in `compiler-resource-audit.json`; they do not establish executed spill cost or the cause of the remaining latency gap.

The implementation stays isolated and opt-in. The main working runtime/default remains unchanged. This experiment establishes performance on one model, one prompt, batch 1 and four A100s; it does not complete the broader two-model/GPU-count matrix.

## What the result means for the next experiment

This is a real scheduling change with a measured effect on the targeted behavior, but it has not produced a FIFO speedup. FIFO already distributes the compiler-arranged tasks without repeated readiness selection or role transitions. Many blocked consumers need unfinished producers; changing their order cannot remove that required computation. This does not prove FIFO is optimal.

We have not isolated the remaining {fast-ref:.3f} ms difference from FIFO. Worker assignment/capacity, runtime bookkeeping and compiler effects differ between those configurations. A useful next control would keep the exact 100-worker FIFO assignment while enabling the added runtime machinery with role switching disabled. That control, together with lighter SM-profiler instrumentation, would distinguish implementation cost from actual scheduling opportunity. It has not been run in this experiment. Register/frame allocations alone do not prove the cause of the slowdown.

## Code and actual commands

Remote run: `/pscratch/sd/r/rb895/team24-mpk/runs/chunked-lending-20261123-25/`. Its frozen `source/` contains the executed implementation. `chunked_lending.cuh` is the phase helper; `add-chunked-lending.py` adds the opt-in runtime fields/allocation/reset/free and Python compile/cache integration to the prior unified-lending source. `MPK_LEND_CHUNK_ROWS=0` keeps whole-pass behavior; positive values require unified lending. The old compiled controls are named explicitly in the driver.

`run-chunks.sh` contains every GPU command and flag, and `submitted-script.sh` preserves Slurm's submitted copy. JSON/CSV files retain all observations. `source-sha256.json`, `executed-source-overlay.tar.gz` and the compact evidence archive preserve provenance. Full tensor snapshots, compiled kernels and raw assigned-profiler CSV/Perfetto exports remain remotely. Local figures are generated by `make-figures.py`.

```sh
sbatch /pscratch/sd/r/rb895/team24-mpk/runs/chunked-lending-20261123-25/run-chunks.sh
```
'''
(root/'README.md').write_text(text)
print('Wrote completed experiment report from saved results.')

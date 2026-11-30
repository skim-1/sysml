"""Summarize the completed, isolated lending experiment from saved evidence."""
from pathlib import Path
import csv
import json
import re
import statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
read = lambda name: json.loads((root / name).read_text())
summary = read('confirmation-summary.json')
assert summary['bad_rank_trials'] == 0
assert all(summary['holdouts'][k]['independent_processes'] == 4 for k in ['reference', 'fast'])
graphs = read('identical-task-graphs.json')
resources = read('compiler-resource-audit.json')
startup = read('lender-startup-analysis.json')
bounds = read('wait-causes-and-global-bounds.json')
durations = read('task-duration-comparison.json')
lat = {r['case']: r for r in read('latency-summary.json')}
selected = read('fast-selection.json')['case']
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
screen = ['compile-reference', 'compile-dynamic-control', 'compile-unified102', 'compile-unified104', 'compile-unified106']
labels = ['FIFO 100/8', 'Earlier lending 104', 'Unified lending 102', 'Unified lending 104', 'Unified lending 106']
for i, name in enumerate(screen):
    v = lat[name]['per_invocation_max_rank_ms']
    axes[0].scatter(v, np.full(len(v), i), color='#b31b1b' if i == 0 else '#337ebd', alpha=.35, s=15)
    axes[0].plot(st.median(v), i, '|', color='black', markersize=14)
    axes[0].annotate(f'{st.median(v):.3f}', (max(v), i), xytext=(4, 0), textcoords='offset points', va='center', fontsize=9)
axes[0].set(yticks=range(5), yticklabels=labels, xlabel='Maximum rank CUDA-event duration (ms)', title='Screen: 30 invocations per process')
axes[0].invert_yaxis(); axes[0].margins(x=.18)
for i, kind in enumerate(['reference', 'fast']):
    values = summary['holdouts'][kind]['process_medians_ms']
    axes[1].scatter(values, [i] * len(values), color='#b31b1b' if i == 0 else '#337ebd', s=50)
    axes[1].plot(st.median(values), i, '|', color='black', markersize=20)
axes[1].set(yticks=[0, 1], yticklabels=['FIFO 100/8', selected.replace('compile-', '')], ylim=(1.6, -.6), xlabel='Process median invocation duration (ms)', title='Fresh holdouts: four processes per arm')
for ax in axes: ax.grid(axis='x', alpha=.2)
fig.suptitle('A smaller lending kernel did not make inference faster')
fig.tight_layout(); fig.savefig(root / 'latency-results.png', dpi=180); fig.savefig(root / 'latency-results.pdf'); plt.close(fig)

rows = []
for name, row in lat.items():
    for i, value in enumerate(row['per_invocation_max_rank_ms']):
        rows.append(dict(case=name, measured_invocation=i, max_rank_ms=value, holdout=name.startswith('repeat-')))
with (root / 'measured-invocations.csv').open('w', newline='') as f:
    out = csv.DictWriter(f, fieldnames=list(rows[0])); out.writeheader(); out.writerows(rows)

profile = read('profile-accounting.json')
phases = ['compute', 'communication', 'dependency_poll', 'block_barrier', 'completion_signaling', 'queue_load', 'other']
colors = ['#159f7d', '#337ebd', '#e6ad00', '#e87500', '#8070b5', '#a3a7ad', '#eeeeee']
fig, ax = plt.subplots(figsize=(10, 4.3))
for i, case in enumerate(['profile-reference', 'profile-fast']):
    rr = [r for r in profile if r['case'] == case]; assert len(rr) == 4
    left = 0
    for key, color in zip(phases, colors):
        value = st.mean(r['unclassified_ms_per_worker'] if key == 'other' else r['phases_ms_per_worker'].get(key, 0) for r in rr)
        ax.barh(i, value, left=left, color=color, label=key.replace('_', ' ') if i == 0 else None)
        if value > 8: ax.text(left + value / 2, i, f'{value:.1f}', ha='center', va='center')
        left += value
ax.set(yticks=[0, 1], yticklabels=['FIFO 100/8', selected.replace('compile-', '')], xlabel='Mean recorded ms per nominal worker across four ranks', title='Assigned SM-profiler accounting (separate instrumented invocations)')
ax.invert_yaxis(); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.24), ncol=4, frameon=False, fontsize=9)
fig.subplots_adjust(left=.19, right=.99, top=.86, bottom=.32)
fig.savefig(root / 'worker-phase-accounting.png', dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.2, 4.4))
for key, label, color in [('fifo_same_task_ready_to_compute_us', 'FIFO: same sends', '#b31b1b'),
                          ('candidate_ready_to_compute_us', 'Unified lending: first borrowed sends', '#337ebd')]:
    values = np.sort([r[key] for r in startup['witnesses']])
    assert (values > 0).all()
    ax.step(values, np.arange(1, len(values)+1)/len(values), where='post', label=label, color=color, linewidth=2)
    ax.axvline(st.median(values), color=color, alpha=.25)
ax.set(xscale='log', xlabel='Confirmed local input readiness to send execution (microseconds, log scale)',
       ylabel='Fraction of selected sends', ylim=(0, 1.04),
       title='Borrowed workers start early sends late')
ax.grid(alpha=.2); ax.legend(loc='center', bbox_to_anchor=(.52, .65), fontsize=9)
fig.text(.5, .015, '272 matched sends; one instrumented invocation per arm. Not a serial latency saving.', ha='center', fontsize=9)
fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(root / 'lender-startup.png', dpi=180); fig.savefig(root / 'lender-startup.pdf'); plt.close(fig)

ref = summary['holdouts']['reference']['median_process_median_ms']
fast = summary['holdouts']['fast']['median_process_median_ms']
table = '\n'.join(f'| {label} | {lat[name]["median_max_rank_ms"]:.3f} |' for label, name in zip(labels, screen))
resource_rows = []
for row in resources:
    allocations = dict(re.findall(r'(REG|STACK|SHARED):(\d+)', row['persistent_kernel_resources']))
    ops = row['static_opcode_counts']
    resource_rows.append(f'| {row["case"].replace("compile-", "")} | {row["static_instruction_count"]:,} | {allocations["REG"]} | {allocations["STACK"]} | {ops.get("LDL", 0)} / {ops.get("STL", 0)} |')
resource_table = '| Kernel | Static instructions | Registers/thread | Stack bytes | Static LDL / STL |\n|---|---:|---:|---:|---:|\n' + '\n'.join(resource_rows)
bound_table = '| Instrumented bound / span, ms | FIFO | Unified lending |\n|---|---:|---:|\n'
by_case = {r['case']: r for r in bounds}
for label, key in [('Task work / peak workers', 'pooled_work_bound_ms'), ('Data-dependency chain', 'cross_gpu_dependency_chain_bound_ms'), ('Data + worker-queue chain', 'fixed_queue_chain_bound_ms'), ('Maximum rank actor span', 'maximum_rank_actor_span_ms')]:
    bound_table += f'| {label} | {by_case["profile-reference"][key]:.3f} | {by_case["profile-fast"][key]:.3f} |\n'
ss = startup['summary']
types = {r['task_type']: r for r in durations['comparison']}
ref_total = sum(r['mean_rank_reference_aggregate_task_ms'] for r in durations['comparison'])
fast_total = sum(r['mean_rank_candidate_aggregate_task_ms'] for r in durations['comparison'])
text = f'''# Further scheduler hill climbing: unified lending

The new implementation passes the recorded correctness checks but remains slower than FIFO. Four fresh processes per arm give a median of process medians of **{ref:.3f} ms for FIFO** and **{fast:.3f} ms for the selected lending variant** ({100*(fast/ref-1):.2f}% longer). We reject this implementation as a performance improvement. The main working runtime was not changed by this experiment.

![Screening and fresh-process comparisons](latency-results.png)

## What changed and why

The previous lending kernel contained two inlined worker execution paths and scheduler state that survived across computation. Its compiled instruction count was almost twice FIFO's. We tested whether one shared worker call site plus shared-memory checkpoint/restore of scheduler state would remove the slowdown. The task graph, task math, queue order, dependencies and communication payload stayed fixed.

All variants initially have 100 compute blocks. Eight scheduler blocks include 2, 4 or 6 lenders, giving peak compute capacity 102, 104 or 106 without exceeding 108 physical blocks per GPU. This is actual scheduler-to-compute role switching. The control uses 100 fixed workers and 8 fixed scheduler blocks.

| Screening configuration | Median invocation ms |
|---|---:|
{table}

The screen selected `{selected}`. Selection timings are excluded from the fresh holdouts. Every process uses 10 warmups and 30 measured invocations; a sample is the maximum of the four rank CUDA-event durations. Ranks and repetitions within a process are not independent process trials. The eight holdout processes used balanced order, fixed before execution. No additional trials were added to seek a favorable result.

## What the compiler measurements establish

{resource_table}

These are static instruction counts and compiler allocations, not executed instruction counts. The unified kernel is smaller, but its reported stack allocation and static local-load/store counts remain high. The experiment rejects the simple claim that eliminating duplicated code is sufficient. It does not prove that stack traffic causes the remaining slowdown. A future compiler/role-state experiment needs to reduce that actual cost and measure it.

## New concrete lead: lending begins too late

![Delay for the same early send tasks](lender-startup.png)

The four borrowed workers' first tasks in every pass are sends. We matched all {ss['checked_first_borrowed_sends']} of these sends to the identical task IDs under FIFO and confirmed input readiness using the local producers' signaling ends. Median readiness-to-send execution is **{ss['candidate_ready_to_compute_us_p50_p95_max'][0]:.3f} µs with lending**, versus **{ss['fifo_same_task_ready_to_compute_us_p50_p95_max'][0]:.3f} µs for the same sends with FIFO**. The lending median readiness-to-first-poll interval is {ss['candidate_ready_to_poll_us_p50_p95_max'][0]:.3f} µs: the delay occurs before these workers begin checking their first task's dependency. In FIFO, all 272 corresponding polls already began before confirmed readiness.

The source explains a concrete restriction: each lending block enqueues its assigned portion of the **entire graph pass**, waits for the borrowed queue's finite endpoint, and only then becomes a worker. No earlier timed task occupies that borrowed worker in this epoch. These early sends can therefore sit ready while their worker is still serving as a scheduler. For GPU 0, sends 102/103 supply reduction 293 on GPUs 2/3; sends 104/105 supply reduction 294 on GPUs 1/2. They carry the first layer's attention-projection tiles.

This is a measured delayed-send opportunity, not a complete attribution of the 11% slowdown. The intervals include dispatch, role admission, descriptor load and instrumentation; overlapping delays cannot be added as wall-time savings. None of these first sends lies on the selected *relaxed* modeled longest paths, which omit dispatch/role-admission timing. We have not established their effect on the uninstrumented end-to-end critical path.

**The strongest next lending experiment is earlier, bounded handoff:** publish a safe prefix of work, execute its borrowed-worker portion, and resume publication. Compare a few chunk sizes with whole-pass lending and FIFO. Every phase needs a correctly published finite queue endpoint, preserved ownership/cursors, and a progress argument that a worker cannot wait for an input whose publication requires its own blocked scheduler. This design is proposed, not implemented or benchmarked in this run. It may recover the lending regression without beating FIFO.

## Assigned-profiler results

![Worker phase accounting](worker-phase-accounting.png)

The chart divides recorded worker phase sums by each configuration's logical worker count and averages four ranks. Yellow includes required waiting for unfinished producers; it is not all avoidable scheduler overhead. Compute and communication ranges are timed tasks, not arithmetic utilization. Nested local-reduction guard ranges are excluded from additive totals. Scheduler ranges overlap worker execution and must not be added to the worker totals. Instrumented timings are analyzed separately from bare latency. Raw per-block timelines remain in the saved CSVs and compact timeline arrays.

{bound_table}

These nested bounds hold recorded task durations fixed and assign zero cost to unmeasured dispatch/signaling/transport. They include verified FIFO ownership/order and sequential pass boundaries. The maximum rank span uses separate local GPU clocks; it is not a clock-aligned global span. Differences between these bounds are constraints, not additive causal overhead buckets or predicted speedups. Peak worker capacity is 100 for FIFO and 104 for the selected lending variant.

Across the same timed task counts, mean summed task duration per rank rises by {100*(fast_total/ref_total-1):.2f}%; sends rise by {types[301]['candidate_percent_change']:.2f}% and attention tasks by {types[116]['candidate_percent_change']:.2f}%. These are descriptive changes in one instrumented invocation per arm. Different placement, code generation, resource contention and profiler effects are not separated. They are not a claim that the attention algorithm changed. The dominant phase increase is other local dependency polling, approximately 110.0 to 138.5 ms per worker; remote reduction polling decreases, approximately 7.3 to 4.7 ms. Thus the trace does not support calling the regression extra network waiting alone.

## Workload and validation

Perlmutter job **61856815**, four A100s, Qwen3-8B, batch 1, formatted 115-token prompt, three generated tokens, 17 graph passes, eight-token chunks, LM-head partitions fixed at 100. Prompt: `"Explain how a GPU executes tasks. " * 12`. All cases retain two alternating communication buffers and the local reduction-input readiness check.

The {summary['all_captured_rank_trials']:,} captured rank/trial records pass token, event-counter, partial-argmax, reduction-consistency and compared active-row tensor checks. Logits, RMSNorm, attention reduction and MLP outputs match the FIFO reference element for element. This is reference agreement, not independent full-model PyTorch verification. All {len(graphs)} exact rank/configuration graph comparisons pass; details are saved in `identical-task-graphs.json`. CPU checks exercise the actual dispatch helper through 17 role transitions and verify default/configuration/cache behavior; they do not replace the GPU checks.

An additional 1,284 dynamic rank/trial checks verify exactly 17 compute-role returns and the exact expected borrowed-task cursor counts. Both assigned-profiler traces reconstruct 509,082 timed tasks per rank against the captured FIFO queues and task types. The assigned profiler remains at commit `71fb1c1629ded75ada34422951f264aa2f3a0832`, with no library changes.

## What else is worth trying

1. **Earlier bounded lending handoff.** Test the newly identified restriction above before further cosmetic compiler refactors. This directly changes when already-ready send producers receive compute capacity.
2. **Stall-triggered look-ahead with complete readiness.** Keep FIFO's fast path when its oldest task is ready. Scan only after it blocks, and include the reduction's additional local input in eligibility. Tune bounded windows and probe frequency. This is different from our earlier always-scanning implementation. The observed overlap is short, so any gain may be small.
3. **Cooperative scheduler dispatch.** Let scheduler-warp lanes distribute a batch of queue writes rather than leaving every write to lane zero. Preserve exact worker ownership, order, release publication and control handling. This differs from the earlier single-thread publication-batch sweep. Profile dispatch cost first; it may already be too small to matter.
4. **Group-local batched stealing, lower priority.** Persistent local queues and batched claims are research-backed designs, but our [earlier stealing analysis](../work-stealing-analysis-20261117/README.md) found little confirmed useful work here, mostly already privately prefetched. An ownership protocol and measured claim cost are prerequisites. We should not promise a gain from a complex stealer on these traces.

The additional CPU hill climb evaluated 84 task placements. None passed the full 17-pass replay improvement gate, so none was sent to the GPU. See the [search, primary-source links and candidate rationale](../placement-hillclimb-20261123/RESEARCH_AND_PLAN.md). These fixed-duration replay results are not measured inference latency. Neither attention nor GEMM tiling/math was modified.

## Reproduction and evidence

`run-unified.sh` contains the exact GPU commands; `submitted-script.sh` preserves Slurm's submitted copy. `add-unified-lending.py` and `unified_lending.cuh` describe the isolated implementation; `executed-source-overlay.tar.gz` and `source-sha256.json` preserve executed source. The FIFO and earlier-lending controls reuse the previously validated compiled kernels named explicitly in the driver. New unified variants compile from this run's frozen source. Library hashes preserve that distinction.

`latency-summary.json`, `measured-invocations.csv`, `confirmation-summary.json`, `correctness-analysis.json`, `compiler-resource-audit.json`, `profile-accounting.json`, `wait-causes-and-global-bounds.json`, `task-duration-comparison.json` and `lender-startup-analysis.json` contain the numbers and startup witnesses. `compact-evidence.tar.gz` retains per-rank trial records and logs. Full tensor snapshots, compiled kernels and raw assigned-profiler CSV/Perfetto exports stay under `/pscratch/sd/r/rb895/team24-mpk/runs/dynamic-unified-20261123-24/`.

```sh
sbatch /pscratch/sd/r/rb895/team24-mpk/runs/dynamic-unified-20261123-24/run-unified.sh
```
'''
(root / 'README.md').write_text(text)
print('Wrote report, figures and measured-invocations.csv from saved evidence.')

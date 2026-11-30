from pathlib import Path
import json,statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
s=json.loads((p/'identity-summary.json').read_text())
labels={'reference':'Original FIFO','sync':'Prepare sync only','state':'Shared worker state only','split':'Zero-lending split path','unified':'Zero-lending unified path'}
fig,ax=plt.subplots(figsize=(10,4.6))
for i,(kind,row) in enumerate(s['arms'].items()):
    v=row['process_medians_ms'];ax.scatter(v,[i]*len(v),color='#b31b1b' if kind=='reference' else '#337ebd',s=40)
    ax.plot(st.median(v),i,'|',ms=18,color='black')
ax.set(yticks=range(5),yticklabels=list(labels.values()),xlabel='Fresh-process median max-rank invocation duration (ms)',
       title='Matched FIFO controls: three fresh processes per arm',ylim=(4.6,-.6));ax.grid(axis='x',alpha=.2)
fig.tight_layout();fig.savefig(p/'identity-latency.png',dpi=180);fig.savefig(p/'identity-latency.pdf');plt.close(fig)
table='\n'.join(f'| {labels[k]} | {v["median_process_ms"]:.3f} | {v["range_ms"][0]:.3f}–{v["range_ms"][1]:.3f} |' for k,v in s['arms'].items())
ci='\n'.join(f'| {labels[v["control"]]} | {v["mean_paired_slowdown_ms"]:.3f} | [{v["descriptive_95pct_t_interval_ms"][0]:.3f}, {v["descriptive_95pct_t_interval_ms"][1]:.3f}] |' for v in s['comparisons'])
scopes='\n'.join(f'| {v["case"]} | {v["max_rank_ms"]:.3f} | {v["warmups"]} |' for v in s['instrumentation_scopes'])
owners=s['full_trace_worker_ownership_checks']
owners_text=('All four ranks have identical worker-by-task assignments over all 17 passes in the full FIFO and zero-lending unified traces.' if len(owners)==4 else 'Full-trace worker-ownership comparison is incomplete; see identity-summary.json for completed ranks.')
checks=json.loads((p/'correctness-analysis.json').read_text())['rank_trials']
assert all(r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count'] and not r['attention_reduction_mismatching_elements'] and not r['mlp_reduction_mismatching_elements'] and all(v['mismatching_elements']==0 for v in r.get('same_prefix_comparison',{}).values()) for r in checks)
text=f'''# FIFO identity diagnostics

Completed Perlmutter job **61894074**. These controls separate some of the runtime changes made for scheduler lending. They are diagnostics, not a new successful scheduling policy.

## Uninstrumented results

| Control | Median of three process medians (ms) | Process range (ms) |
|---|---:|---:|
{table}

![Fresh-process results](identity-latency.png)

| Control minus FIFO | Mean paired difference (ms; positive is slower) | Descriptive 95% t interval (ms) |
|---|---:|---:|
{ci}

Only three process blocks were collected for each comparison. These intervals are descriptive, with four comparisons and no multiplicity adjustment. Repeated invocations inside one process are not independent experiment replicates. The split control is an unconfirmed performance lead; its interval includes no benefit.

## What the controls change

Every primary control uses 100 workers, eight scheduler CTAs, the same per-worker FIFO queues, and the original control-event routing. Sync adds only the prepare-stream synchronization. State adds the explicit shared worker-state interface. Split and unified retain their dynamic runtime machinery but lend zero scheduler blocks. Restoring the original control routing matters: dynamic variants normally pin control events to scheduler 0, which also changes worker assignment across iterations.

{owners_text}

The results do not support shared worker state or prepare synchronization alone as explanations for the full active-lending regression. Zero-lending unified is slower in this small experiment, but its difference is much smaller than the earlier active-lending slowdown. Active lending also changes worker assignment, resource counts and phase handoffs; subtracting these timings does not isolate any one of those effects.

Static compiled resources are in `compiler-resource-audit.json`. Stack allocation and instruction counts are not measurements of executed spills or instruction-cache misses. No such causal claim is made.

## Instrumentation scopes

| Scope/case | Single measured max-rank invocation (ms) | Warmups |
|---|---:|---:|
{scopes}

The assigned `leepoly/sm-profiler` is unchanged. Scheduler-only mode disables worker marker call sites while keeping scheduler markers. Both scopes use ten warmups. These are separate instrumented binaries and one measured invocation each; their timings must not be substituted for the uninstrumented comparison.

Full tracing produces invocation times around 190–194 ms in these captures, while scheduler-only tracing is around 157 ms. This illustrates why a full-trace delay cannot automatically be treated as an equally large delay in the bare run. These differences also include compilation and execution perturbations, not an isolated timer-call cost.

## Correctness and workload

All **{len(checks):,} rank/trial checks** pass: output tokens, event counters, partial argmax, final reductions, and bitwise agreement with FIFO for the selected final active-row logits, RMSNorm, attention-reduction and MLP tensors. This is agreement with FIFO on this workload, not an independent complete-model reference test.

Qwen3-8B, four A100s on one node, batch 1, 115 formatted input tokens, three generated tokens, and 17 graph passes. Each uninstrumented process has ten warmups and 30 measured invocations. Head partitions remain 100; two alternating receive buffers and the local-reduction readiness guard remain enabled. The active-lending anchor is excluded from the primary control comparisons.

## Evidence

`run-identity.sh` and `submitted-script.sh` record the actual commands. `identity-summary.json` contains process medians, paired differences and ownership checks. `correctness-analysis.json`, `completeness-validation.json`, `identical-task-graphs.json`, `zero-role-validation.json` and the profiler replay summaries contain validation details. `source-sha256.json` freezes source, libraries, profiler version and raw trace identities. Source snapshots have no Git history; no base-source commit is asserted.

Remote run: `/pscratch/sd/r/rb895/team24-mpk/runs/fifo-identity-20261123-26`.
'''
(p/'README.md').write_text(text)
print('Wrote diagnostic report and latency figure')

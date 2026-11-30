"""Report the independent runtime-configuration confirmation."""
from pathlib import Path
import csv,json,statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
read=lambda n:json.loads((p/n).read_text())
s=read('holdout-summary.json');ref=s['arms']['reference'];cand=s['arms']['candidate'];ci=s['descriptive_95pct_t_interval_ms']
checks=read('correctness-analysis.json')['rank_trials'];ownership=read('profile-ownership-validation.json')
assert len(checks)==2328 and len(ownership)==4
for r in checks:
    assert r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count']
    assert not r['attention_reduction_mismatching_elements'] and not r['mlp_reduction_mismatching_elements']
    assert len(r['same_prefix_comparison'])==4 and all(v['mismatching_elements']==0 for v in r['same_prefix_comparison'].values())
assert ci[0]>0
percent=100*(1-cand['median_process_ms']/ref['median_process_ms'])
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(11,4.6))
for row in s['fresh_pairs']:axes[0].plot([0,1],[row['reference'],row['candidate']],color='#ccc',lw=1)
for i,(kind,row) in enumerate(s['arms'].items()):
    vals=row['process_medians_ms'];axes[0].scatter([i]*len(vals),vals,s=45,color='#777' if i==0 else '#b31b1b')
    axes[0].plot(i,st.median(vals),'_',ms=20,color='black')
axes[0].set(xticks=[0,1],xticklabels=['Original FIFO','Zero-lending split path'],ylabel='Process median max-rank invocation time (ms)',title='Six fresh counterbalanced process pairs')
benefits=[x['benefit_ms'] for x in s['fresh_pairs']]
axes[1].bar(range(1,7),benefits,color='#b31b1b');axes[1].axhline(0,color='black',lw=.8)
axes[1].axhline(s['mean_paired_benefit_ms'],color='#555',ls='--',label=f'Mean {s["mean_paired_benefit_ms"]:.3f} ms')
axes[1].set(xlabel='Fresh process pair',ylabel='FIFO minus candidate (ms; positive is faster)',title='Every confirmation pair favors the candidate',ylim=(0,max(benefits)*1.18));axes[1].legend(loc='upper left',frameon=False)
fig.suptitle(f'{percent:.2f}% lower median latency; paired 95% interval [{ci[0]:.3f}, {ci[1]:.3f}] ms')
fig.tight_layout();fig.savefig(p/'confirmation-latency.png',dpi=180);fig.savefig(p/'confirmation-latency.pdf');plt.close(fig)
profiles=read('profile-accounting.json');phases=['compute','communication','dependency_poll','block_barrier','queue_load','completion_signaling','other']
palette=['#159f7d','#337ebd','#e6ad00','#e87500','#a3a7ad','#8070b5','#eee']
fig,ax=plt.subplots(figsize=(10,3.8));phase_rows=[]
for i,name in enumerate(['profile-reference','profile-candidate']):
    rr=[r for r in profiles if r['case']==name];assert len(rr)==4
    vals=[st.mean(r['unclassified_ms_per_worker'] if k=='other' else r['phases_ms_per_worker'].get(k,0) for r in rr) for k in phases]
    phase_rows.append(vals);left=0
    for k,c,v in zip(phases,palette,vals):
        ax.barh(i,v,left=left,color=c,label=k.replace('_',' ') if i==0 else None)
        if v>10:ax.text(left+v/2,i,f'{v:.2f}',ha='center',va='center',fontsize=9)
        left+=v
ax.set(yticks=[0,1],yticklabels=['Original FIFO','Zero-lending split path'],xlabel='Recorded ms per worker, averaged across four ranks',title='Separate instrumented invocations: worker phase accounting',ylim=(1.7,-.7))
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.24),ncol=4,frameon=False,fontsize=8)
fig.subplots_adjust(left=.20,right=.99,top=.83,bottom=.30);fig.savefig(p/'worker-phase-accounting.png',dpi=180);plt.close(fig)
arms='\n'.join(f'| {label} | '+', '.join(f'{v:.3f}' for v in row['process_medians_ms'])+f' | {row["median_process_ms"]:.3f} |' for label,row in [('Original FIFO',ref),('Zero-lending split runtime',cand)])
phase_table='\n'.join('| '+label+' | '+' | '.join(f'{v:.3f}' for v in vals)+' |' for label,vals in zip(['Original FIFO','Zero-lending split runtime'],phase_rows))
bounds=read('wait-causes-and-global-bounds.json')
bound_table='\n'.join(f'| {r["case"]} | {r["cross_gpu_dependency_chain_bound_ms"]:.3f} | {r["fixed_queue_chain_bound_ms"]:.3f} | {r["maximum_rank_actor_span_ms"]:.3f} |' for r in sorted(bounds,key=lambda r:r['case'],reverse=True))
text=f'''# Faster FIFO runtime configuration: independent confirmation

**Perlmutter job 61897094 completed successfully.** The zero-lending split runtime has **{percent:.2f}% lower median latency** on this workload: **{cand['median_process_ms']:.3f} ms versus {ref['median_process_ms']:.3f} ms**. All six new process pairs favor it, and all 2,328 rank/trial correctness checks pass.

This is a faster **implementation/configuration of FIFO**, not evidence that a new task-order policy beats FIFO. Both cases have the same task graph and worker queue order. No scheduler block is borrowed or dynamically reassigned in the winning configuration.

## Confirmation result

| Configuration | Six fresh process medians (ms) | Median of process medians (ms) |
|---|---|---:|
{arms}

The mean paired benefit is **{s['mean_paired_benefit_ms']:.3f} ms**, with descriptive 95% t interval **[{ci[0]:.3f}, {ci[1]:.3f}] ms**. This interval uses six process pairs, not the 360 repeated invocations as independent samples. The candidate was fixed using the earlier run-26 lead; run-26 timings are excluded from this confirmation. The positive direction appears in two allocations, but other models and workloads remain untested.

![Independent paired confirmation](confirmation-latency.png)

## What we changed

The earlier dynamic runtime introduced a split worker entry, explicit shared worker state, prepare-stream synchronization and runtime bookkeeping for finite epochs. The diagnostic mode `MPK_IDENTITY_CONTROL=zero_split` retains that compiled/runtime path but sets the number of borrowed blocks to zero. It also restores original FIFO control-event routing. Without that restoration, dynamic variants pin control events to scheduler 0 and change worker assignment across iterations, which would confound the comparison.

The saved configuration uses:

```text
queue policy: FIFO
runtime policy: dynamic_state
identity control: zero_split
workers: 100
scheduler CTAs: 8
borrowed blocks: 0
unified worker entry: disabled
chunked handoff: disabled
```

The implementation is in the executed source snapshot's `python/mirage/mpk/persistent_kernel.py`, `include/mirage/persistent_kernel/persistent_kernel.cuh` and `demo/qwen3/demo.py`. `MPK_ALLOW_ZERO_LENDING` permits this diagnostic configuration and retains original control routing. The explicit identity-mode and compiled-cache checks prevent loading a different runtime configuration accidentally.

This path still contains bookkeeping intended for lending. The result does not establish that those extra operations are intrinsically beneficial. Code generation, memory layout, dispatch and execution timing differ; the experiment has not isolated which change causes the benefit. Static stack size and instruction counts cannot answer that question alone. This remains an opt-in experimental configuration, with original FIFO preserved as the default.

## Workload and measurement

Qwen3-8B; four A100s on one Perlmutter node; batch 1; raw prompt `"Explain how a GPU executes tasks. " * 12`; 115 formatted prompt tokens; three generated tokens; 17 graph passes. Both cases use 100 LM-head partitions, two alternating receive buffers and the local-reduction readiness guard. Tensor math, attention, tile sizes, communication volume and GPU count are unchanged.

Two initial sanity-check processes are excluded from the comparison. Twelve new processes run in the fixed order FIFO/candidate, candidate/FIFO, repeated three times. Each process has ten warmups and 30 measured invocations. CUDA events measure the fixed prefill/decode invocation; the metric is the maximum rank-local duration across four ranks. It is not a single-layer latency measurement. Model loading, compilation and trace serialization are outside that interval.

## What the assigned SM profiler shows

One separate full-profile invocation per case follows ten warmups, using the unchanged assigned `leepoly/sm-profiler`. All four rank traces reconstruct the same task graph and the same worker-by-task assignment over all 17 passes. Dynamic role counters are zero, confirming that no borrowed work ran.

| Instrumented case | Compute | Send tasks | Dependency poll | Block barrier | Queue/load | Signaling | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
{phase_table}

Values are ms per worker, averaged across four ranks. The candidate records about 1.77 ms less dependency polling per worker in these captures. Compute/send sums are close. This is consistent with shorter stalls, but does not prove a 1.77 ms removable polling-loop cost: readiness timing, runtime behavior, instrumentation and critical-task durations interact. Concurrent worker waits are not additive serial savings.

![Instrumented worker time accounting](worker-phase-accounting.png)

![Assigned-profiler worker timelines](worker-timelines.png)

Each row is one worker block. These timelines use 50 µs samples and each GPU's own first recorded actor as its origin. Short events can disappear at this scale; the exact CSV ranges remain available. Green means inside a task timer, not full arithmetic-unit utilization.

| Instrumented case, ms | Data chain | Data + FIFO chain | Maximum rank actor span |
|---|---:|---:|---:|
{bound_table}

These bounds use each case's own measured task durations and relax signaling, transport and dispatch costs to zero. The graph and FIFO edges are identical; the lower measured-duration chain does **not** mean the dependency structure became shorter. Full profiling changes execution time, so these values must not be subtracted from the uninstrumented latency. GPU clocks are not cross-aligned.

## Validation and remaining uncertainty

All **2,328 rank/trial records** pass output-token, event-counter, partial-argmax, final reduction and selected active-row tensor checks. Final active-row logits, RMSNorm, attention-reduction and MLP values agree bitwise with FIFO. This is agreement with the tested FIFO reference, not an independent full-model reference proof. Exact graph checks and all four full-trace ownership checks pass. All dynamic role counters remain zero.

The [compiler-order hill climb](../compiler-hillclimb-20261123/README.md) is a separate result: 6,401 candidate evaluations produced a small training-model improvement, but its fresh GPU comparison was inconclusive. This confirmation must not be used as evidence that the reordered graph or work stealing helped.

The next useful diagnostic is to remove or isolate individual pieces of the zero-lending runtime while retaining the exact queue order, then check whether the benefit survives. That would distinguish code-generation/memory-layout effects from useful runtime changes. We have not performed that additional ablation or claimed an optimal implementation.

## Evidence and exact commands

`run-confirmation.sh` and `submitted-script.sh` contain the actual commands, CLI options, cached-library paths and process order. `experiment-plan.json` predates the confirmation. `holdout-summary.json`, `latency-summary.json` and `process-results.csv` retain the measurements. `correctness-analysis.json`, `completeness-validation.json`, `identical-task-graphs.json`, `zero-role-validation.json` and `profile-ownership-validation.json` contain validation results. `source-sha256.json` freezes source, libraries, profiler version and raw trace identities; `executed-source-overlay.tar.gz` retains the executed source files.

Remote run: `/pscratch/sd/r/rb895/team24-mpk/runs/zero-split-confirmation-20261123-28`.

Large raw assigned-profiler CSV files and tensor snapshots remain in that remote directory. Compact evidence is retained locally. No default runtime or Google document/poster was changed during this experiment.
'''
(p/'README.md').write_text(text)
with (p/'process-results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['arm','process','median_max_rank_ms']);w.writeheader()
    for arm,row in s['arms'].items():
        for i,v in enumerate(row['process_medians_ms'],1):w.writerow(dict(arm=arm,process=i,median_max_rank_ms=v))
print('Wrote confirmation report, figures and process CSV; median latency reduction',percent)

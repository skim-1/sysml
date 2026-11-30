from pathlib import Path
import json,statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
labels={'math':'Math tile order','communication':'Math + send order','reductions':'Math + send + reduction order'}
colors={'math':'#5b8db8','communication':'#269e89','reductions':'#b31b1b'}
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for family,folder in [('math',p),('communication',p/'communication'),('reductions',p/'reductions')]:
    result=json.loads((folder/'result.json').read_text());baseline=np.asarray(result['baseline_ns'])
    rows=[json.loads(line) for line in (folder/'search-history.jsonl').read_text().splitlines()]
    ys=[];xs=[];last=baseline.copy()
    for i,row in enumerate(rows,1):
        if row['accepted']:last=np.asarray(row['bounds_ns'])
        xs.append(i);ys.append((baseline-last)/1000)
    ys=np.asarray(ys);axes[0].plot(xs,ys.mean(axis=1),color=colors[family],label=labels[family])
    axes[0].fill_between(xs,ys.min(axis=1),ys.max(axis=1),color=colors[family],alpha=.15)
    vals=(baseline-np.asarray(result['candidate_ns']))/1000;i=list(labels).index(family)
    axes[1].scatter(vals,[i]*len(vals),color=colors[family],s=40)
    axes[1].annotate(f'{vals.min():.1f}–{vals.max():.1f} µs',(vals.max(),i),xytext=(6,0),textcoords='offset points',va='center')
axes[0].set(xlabel='Candidate arrangements evaluated in this family',ylabel='Reduction in fixed-duration FIFO bound (µs)',title='Compiler schedule hill climb: three training captures')
axes[0].legend(frameon=False,fontsize=8);axes[0].grid(alpha=.2)
axes[1].set(yticks=range(3),yticklabels=list(labels.values()),xlabel='Modeled reduction over 17 passes (µs)',title='Selected plans: three training-duration sets',xlim=(0,107),ylim=(2.6,-.6))
axes[1].grid(axis='x',alpha=.2)
fig.suptitle('Training-model improvements only — not measured GPU speedups')
fig.text(.5,.015,'Lines: mean across three training captures; shading: range. The red search starts from the selected send-order plan.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.04,1,1));fig.savefig(p/'compiler-search.png',dpi=180);fig.savefig(p/'compiler-search.pdf');plt.close(fig)
if (p/'holdout-summary.json').exists():
    result=json.loads((p/'holdout-summary.json').read_text());lat=json.loads((p/'latency-summary.json').read_text());screen={r['case']:r for r in lat if r['case'].startswith('screen-') or r['case']=='compile-reference'}
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    names=['compile-reference','screen-math','screen-communication','screen-reductions']
    for i,name in enumerate(names):
        v=screen[name]['per_invocation_max_rank_ms'];axes[0].scatter(v,[i]*len(v),alpha=.25,s=15,color='#777' if i==0 else list(colors.values())[i-1]);axes[0].plot(st.median(v),i,'|',color='black',ms=15)
    axes[0].set(yticks=range(4),yticklabels=['FIFO',*labels.values()],xlabel='Maximum-rank CUDA-event duration (ms)',title='Screening; excluded from confirmation',ylim=(3.6,-.6))
    for row in result['fresh_pairs']:axes[1].plot([0,1],[row['reference'],row['candidate']],color='#ccc',lw=1)
    for i,kind in enumerate(['reference','candidate']):
        vals=result['arms'][kind]['process_medians_ms'];axes[1].scatter([i]*len(vals),vals,s=40,color='#777' if i==0 else '#b31b1b');axes[1].plot(i,st.median(vals),'_',color='black',ms=20)
    axes[1].set(xticks=[0,1],xticklabels=['Original FIFO','Selected compiled plan'],ylabel='Process median invocation duration (ms)',title='Six fresh counterbalanced process pairs')
    ci=result['descriptive_95pct_t_interval_ms'];fig.suptitle(f'Mean paired benefit {result["mean_paired_benefit_ms"]:.3f} ms; descriptive 95% interval [{ci[0]:.3f}, {ci[1]:.3f}] ms')
    fig.tight_layout();fig.savefig(p/'gpu-latency.png',dpi=180);fig.savefig(p/'gpu-latency.pdf');plt.close(fig)
print('Saved available compiler search / GPU latency figures')

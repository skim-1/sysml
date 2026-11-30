from pathlib import Path
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
p=Path(__file__).resolve().parent;s=json.loads((p/'summary.json').read_text())['cases']
colors=['#1b9e77','#e6ab02','#e66101','#a9acb1','#7570b3','#eeeeee']
fig,axes=plt.subplots(1,2,figsize=(6.5,3.25),gridspec_kw={'width_ratios':[1,1.25]})
for j,(mode,label,c) in enumerate([('baseline_latency_ms','Without tracing','#377eb8'),('profiled_latency_ms','Assigned profiler','#a65d23')]):
 for i,k in enumerate(['short','long']):
  x=i+(j-.5)*.25;v=s[k][mode]['values'];axes[0].scatter([x+(n-2)*.025 for n in range(5)],v,color=c,s=13,label=label if i==0 else None)
axes[0].set_xticks([0,1],['36 tokens','115 tokens']);axes[0].set_ylabel('CUDA-event invocation latency (ms)');axes[0].set_title('Five trials per mode and prompt',fontsize=10);axes[0].legend(fontsize=7,frameon=False,loc='upper left')
phasekeys=['compute','worker_dependency_poll','worker_block_barrier','worker_queue_wait_and_load','worker_completion_signaling'];labs=['Compute','Dependency polling','Block barrier','Queue/loading','Signaling','Between markers + endpoints']
for i,k in enumerate(['short','long']):
 v=s[k]['normalized_phases_ms'];left=0
 vals=[v[n]['mean']for n in phasekeys]+[sum(z['mean']for z in s[k]['normalized_residual_ms'].values())]
 for a,c in zip(vals,colors):axes[1].barh(i,a,left=left,color=c);left+=a
axes[1].set_yticks([0,1],['36 tokens','115 tokens']);axes[1].invert_yaxis();axes[1].set_xlabel('Mean aggregate worker time ÷ 96 (ms)');axes[1].set_title('Polling and barrier are now separate',fontsize=10)
fig.legend([Patch(color=c)for c in colors],labs,loc='lower center',bbox_to_anchor=(.5,-.09),ncol=3,fontsize=7,frameon=False)
fig.tight_layout();fig.savefig(p/'followup-results.png',dpi=220,bbox_inches='tight');plt.close(fig)
rows=list(csv.DictReader((p/'trial-bounds.csv').open()))
cell=[[('S'if r['case']=='short'else'L')+r['trial']]+[f"{float(r[k]):.3f}"for k in ['recorded_span_ms','work_bound_ms','work_gap_ms','critical_path_bound_ms','span_minus_tighter_bound_ms']]for r in rows]
fig,ax=plt.subplots(figsize=(6.5,3.2));ax.axis('off');tab=ax.table(cellText=cell,colLabels=['Trial','Span','Work / 96','Work gap','Chain','Span − chain'],loc='center',cellLoc='center');tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.35)
for (r,c),cl in tab.get_celld().items():
 cl.set_edgecolor('#dddddd');cl.set_linewidth(.5)
 if r==0:cl.set_facecolor('#dfe8f1')
 elif r>5:cl.set_facecolor('#f3f5f7')
ax.set_title('Every measured trace: all values in milliseconds\nS: 36-token prompt · L: 115-token prompt',fontsize=10,pad=13)
fig.tight_layout();fig.savefig(p/'trial-bounds.png',dpi=220,bbox_inches='tight');plt.close(fig)
# Per-iteration comparisons avoid mistaking more graph repetitions for skew.
fig,axes=plt.subplots(1,2,figsize=(6.5,2.5))
for ax,key,title,ylabel in [(axes[0],'poll_ms_per_graph','Polling per graph execution','Normalized worker ms / graph'),(axes[1],'attention_mean_tile_us','Measured attention tile duration','Mean microseconds / tile')]:
 for i,k in enumerate(['short','long']):ax.scatter([i+(n-2)*.03 for n in range(5)],s[k][key]['values'],color='#377eb8',s=17)
 ax.set_xticks([0,1],['36 tokens','115 tokens']);ax.set_title(title,fontsize=10);ax.set_ylabel(ylabel)
fig.tight_layout();fig.savefig(p/'workload-sensitivity.png',dpi=220,bbox_inches='tight');plt.close(fig)

from pathlib import Path
import json,statistics,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
s=json.loads((P/'summary.json').read_text());cases=s['cases'];policies=['fifo','static_control','static_critical'];labels=['FIFO','Identity table','Critical-path priority'];colors=['#666666','#287e8d','#b31b1b'];result={}
fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
for i,p in enumerate(policies):
 blocks=[v for k,v in cases.items() if k.startswith('repeat-') and k.endswith('-'+p) and v['exit_code']==0]
 if len(blocks)!=2:raise RuntimeError(f'{p}: expected two held-out process blocks')
 values=[t for b in blocks for t in b['trials_max_rank_ms']];means=[b['mean_ms'] for b in blocks]
 result[p]={'mean_ms':statistics.mean(values),'process_means_ms':means,'min_ms':min(values),'max_ms':max(values),'measured_invocations':len(values)}
 ax.bar(i,statistics.mean(values),color=colors[i],width=.55)
 ax.scatter(i+np.linspace(-.12,.12,len(values)),values,s=14,color='black',alpha=.45)
 ax.scatter([i-.12,i+.12],means,color='white',edgecolor='black',s=65,marker='D',zorder=4)
 ax.text(i,max(values)+5,f'{statistics.mean(values):.3f} ms',ha='center')
ax.set_xticks(range(3),labels);ax.set_ylabel('Invocation latency (ms; maximum of four rank timers)');ax.set_title('Uninstrumented, four A100s, 115-token prompt\n20 measured invocations per policy; diamonds = process means');ax.spines[['top','right']].set_visible(False)
ax.set_ylim(0,max(x['max_ms'] for x in result.values())*1.1);fig.savefig(P/'uninstrumented-latency.png',dpi=180);fig.savefig(P/'uninstrumented-latency.pdf');plt.close(fig)
base=result['fifo']['mean_ms'];control=result['static_control']['mean_ms'];priority=result['static_critical']['mean_ms']
result['comparison']={'priority_latency_change_vs_fifo_percent':100*(priority/base-1),'control_latency_change_vs_fifo_percent':100*(control/base-1),'priority_latency_change_vs_control_percent':100*(priority/control-1)}
(P/'benchmark-analysis.json').write_text(json.dumps(result,indent=2)+'\n')
with (P/'benchmark-trials.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['case','invocation','max_rank_gpu_elapsed_ms'])
 for name,v in cases.items():
  if v['exit_code']==0:
   for i,x in enumerate(v['trials_max_rank_ms'],1):w.writerow([name,i,x])
profile_path=P/'profile-analysis-summary.json'
if profile_path.exists():
 prof=json.loads(profile_path.read_text());keys=['compute','communication','poll','barrier','queue_load','signaling'];pc=['#199b78','#3b80b7','#e5ad00','#df681b','#9d9fa6','#8074b9'];fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained');left=np.zeros(3);ph={}
 for key,color in zip(keys,pc):
  vals=[np.mean([r['phase_ms_per_worker'].get(key,0) for r in prof[p]['ranks']]) for p in policies]
  ax.barh(range(3),vals,left=left,color=color,label=key.replace('_',' '));left+=vals
 for p in policies:
  rows=prof[p]['ranks'];ph[p]={k:statistics.mean(r[k] for r in rows) for k in ['actor_span_ms','work_bound_ms','work_bound_gap_ms','unclassified_gap_ms','local_unfinished_ms_per_worker','local_release_uncertainty_ms_per_worker','local_confirmed_ready_poll_ms_per_worker','remote_poll_ms_per_worker','consumer_poll_before_selected_producer_execution_ms_per_worker','consumer_poll_while_selected_local_producer_ready_unstarted_ms_per_worker','scheduler_processing_ms_per_warp']}
 ax.set_yticks(range(3),labels);ax.invert_yaxis();ax.set_xlabel('Recorded worker phase time / 96 (ms), averaged over ranks');ax.set_title('Instrumented diagnostic run: worker phase accounting\nOne measured invocation per policy; separate from latency benchmark');ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False);ax.spines[['top','right']].set_visible(False);fig.savefig(P/'profile-phase-accounting.png',dpi=180);plt.close(fig)
 (P/'profile-analysis-means.json').write_text(json.dumps(ph,indent=2)+'\n')
print(json.dumps(result,indent=2))

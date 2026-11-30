from pathlib import Path
import json,csv,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
D=json.loads((P/'stealing-analysis.json').read_text());rows=D['per_trace'];M=D['means']
with (P/'per-trace-summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['trial','rank','kind','coexist_union_wall_ms','assumed_overhead_us','distinct_tasks_fitting','model_zero_slack_tasks_fitting','model_near_2us_tasks_fitting'])
 for r in rows:
  for kind,v in r['kinds'].items():
   for h,x in v['by_overhead'].items():w.writerow([r['trial'],r['rank'],kind,v['coexist_union_wall_ms'],h,x['distinct_tasks_fitting'],x['model_zero_slack_tasks_fitting'],x['model_near_2us_tasks_fitting']])
# Verify every saved witness against independent inequalities and mapped trace data.
cache={};checked=0
for e in D['examples']:
 key=e['rank'],e['trial']
 if key not in cache:cache[key]=np.load(P.parent/'trace-attribution-20261109'/f'4g-long-r{key[0]}-t{key[1]}-mapped.npz')['tasks']
 a=cache[key];i=e['iteration']-1;t=e['candidate_task'];hi=e['helper_blocked_iteration']-1;ht=e['helper_blocked_task'];di=e['victim_busy_iteration']-1;dt=e['victim_busy_task']
 s=e['hypothetical_start_ns'];end=e['hypothetical_finish_ns'];cost=round(e['modeled_overhead_us']*1000);cs=s+cost
 assert a[i,t,8]==e['victim_worker'] and a[hi,ht,8]==e['helper_worker'] and e['victim_worker']!=e['helper_worker']
 assert e['ready_upper_ns']<=s and e['all_partition_tasks_published_by_ns']<=s
 assert a[hi,ht,2]<=s<end<=a[hi,ht,3]
 assert a[di,dt,0]<=s and cs<a[di,dt,1]
 assert end-cs==a[i,t,5]-a[i,t,0]
 assert cs<a[i,t,0]
 if e['kind']=='unclaimed_global_queue':assert cs<e['owner_prefetch_start_ns']
 else:assert e['owner_prefetch_end_ns']<=s and cs<e['owner_poll_start_ns']
 checked+=1
stages=collections.Counter()
for r in rows:
 for v in r['kinds'].values():stages.update(v['by_overhead']['0']['by_stage'])
validation={'traces':len(rows),'trials':5,'independently_rechecked_saved_witnesses':checked,'witness_checks_pass':True,'all_zero_cost_fitting_task_stage_counts':dict(stages),'note':'Witness checks verify frozen-timing arithmetic, not migration correctness.'}
(P/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
colors=['#b31b1b','#287e8d'];names=['Not yet prefetched','Already in private buffer'];kinds=list(M)
for j,k in enumerate(kinds):
 vals=[r['kinds'][k]['coexist_union_wall_ms'] for r in rows]
 ax[0].bar(j,np.mean(vals),color=colors[j],width=.5)
 ax[0].scatter(np.full(20,j)+np.linspace(-.12,.12,20),vals,color='black',s=10,alpha=.5)
 ax[0].text(j,max(vals)+.015,f'Mean {np.mean(vals):.3f} ms',ha='center')
 hs=[0,.5,1,2,5];ys=[M[k]['by_overhead'][str(h)]['distinct_tasks_fitting'] for h in hs]
 ax[1].plot(hs,ys,'o-',color=colors[j],label=names[j]);
 for h,y in zip(hs,ys):ax[1].annotate(f'{y:g}',(h,y),xytext=(4,5 if j else -15),textcoords='offset points',fontsize=9)
ax[0].set_xticks([0,1],names);ax[0].set_ylabel('Confirmed overlap union per GPU run (ms)');ax[0].set_ylim(0,.85);ax[0].set_title('A. Busy owner + locally blocked helper')
ax[1].set_xlabel('Assumed extra stealing cost (µs)');ax[1].set_ylabel('Candidate tasks passing timing test / GPU run');ax[1].set_ylim(-50,930);ax[1].legend(frameon=False);ax[1].set_title('B. Cost quickly removes candidates')
fig.suptitle('Four-GPU FIFO, 115-token prompt: limited confirmed stealing opportunities',fontsize=14)
fig.savefig(P/'stealing-opportunities.png',dpi=180);fig.savefig(P/'stealing-opportunities.pdf');plt.close(fig)
print(json.dumps(validation,indent=2))

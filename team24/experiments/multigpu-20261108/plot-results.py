from pathlib import Path
import json,csv,tarfile,io,math,statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
S=json.loads((R/'multigpu-summary.json').read_text())['cases']
rows=list(csv.DictReader((R/'rank-trial-phase-summary.csv').open()))
keys=['compute','communication_task','dependency_poll','block_barrier','queue_load','completion_signal','other']
labels=['Compute task','Communication task','Dependency poll','Block barrier','Queue/load','Signaling','Other']
colors=['#1b9e77','#377eb8','#e6ab02','#e66101','#a9acb1','#7570b3','#e9e9e9']
# Four independent local clock origins. This is not cross-GPU clock alignment.
fig,axes=plt.subplots(4,1,figsize=(8,5.2),sharey=True)
with tarfile.open(R/'short-last-traces.tar.gz','r:gz') as tar:
 for rank,ax in enumerate(axes):
  span=round(float(next(x['actor_span_ms']for x in rows if x['case']=='short'and x['rank']==str(rank)and x['trial']=='5'))*1e6)
  bins=2000;step=span/bins;diff=np.zeros((6,bins+1),dtype=np.int32);partial=np.zeros((6,bins));origin=None
  f=csv.reader(io.TextIOWrapper(tar.extractfile(f'short/profiled/assigned.rank{rank}.trial-04.csv')));hdr=next(f);idx={k:hdr.index(k)for k in ['actor','event_no','event_type','start_ns','end_ns']}
  for x in f:
   n=int(x[idx['event_no']]);a=int(x[idx['start_ns']]);b=int(x[idx['end_ns']])
   if origin is None:
    assert n in (0,4);origin=a
   if x[idx['actor']]!='worker'or int(x[idx['event_type']])!=0 or n==0:continue
   k=0 if 8<=n<=28 else {31:1,2:2,30:3,1:4,3:5}.get(n)
   if k is None:continue
   a=max(0,a-origin);b=min(span,b-origin);lo=int(a//step);hi=int(b//step)
   if b<=a:continue
   if lo==hi:
    if lo<bins:partial[k,lo]+=(b-a)/step
   else:
    if lo<bins:partial[k,lo]+=((lo+1)*step-a)/step
    if hi<bins:partial[k,hi]+=(b-hi*step)/step
    if hi>lo+1:diff[k,lo+1]+=1;diff[k,min(hi,bins)]-=1
  counts=np.cumsum(diff[:,:-1],axis=1)+partial;assert (counts>=-1e-7).all()and(counts.sum(axis=0)<=96+1e-7).all()
  counts=np.vstack([counts,96-counts.sum(axis=0)]);t=(np.arange(bins)+.5)*step/1e6
  ax.stackplot(t,*counts,colors=colors,linewidth=0);ax.set_ylim(0,96);ax.set_xlim(0,span/1e6);ax.set_yticks([0,48,96]);ax.set_ylabel(f'GPU {rank}\nworkers');ax.grid(axis='y',alpha=.15)
axes[-1].set_xlabel('Milliseconds from each GPU’s own first recorded actor')
fig.suptitle('Four GPUs: worker phases, short prompt, trial 5',y=.995,fontsize=12)
fig.legend(labels,loc='lower center',ncol=4,bbox_to_anchor=(.5,-.045),frameon=False,fontsize=9)
fig.tight_layout(rect=(0,.02,1,.97));fig.savefig(R/'four-gpu-worker-phases.png',dpi=190,bbox_inches='tight');plt.close(fig)
# Worker-time accounting. Average per-rank phase sums /96, not CUDA latency.
fig,ax=plt.subplots(figsize=(8,3.8));bottom=np.zeros(2)
for key,label,color in zip(keys,labels,colors):
 vals=[statistics.mean(r[key+'_ms_per_worker']for r in S[c]['trace_means_by_rank'].values())for c in ['short','long']]
 ax.barh([0,1],vals,left=bottom,color=color,label=label,height=.55)
 if key in ['compute','communication_task','dependency_poll']:
  for y,v,l in zip([0,1],vals,bottom):ax.text(l+v/2,y,f'{v:.1f}',ha='center',va='center',fontsize=10)
 bottom+=vals
ax.set_yticks([0,1],['36 tokens','115 tokens']);ax.invert_yaxis();ax.set_xlabel('Mean per-GPU worker-phase sums / 96 (ms)');ax.set_xlim(0,205);ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.18),frameon=False,fontsize=9);ax.set_title('Four GPUs: polling remains the largest noncompute category')
fig.tight_layout();fig.savefig(R/'four-gpu-phase-accounting.png',dpi=190,bbox_inches='tight');plt.close(fig)
if all('one_gpu_control_baseline_gpu_ms'in S[c]for c in ['short','long']):
 fig,axes=plt.subplots(1,2,figsize=(9,3.8))
 for ax,case,title in zip(axes,['short','long'],['36 input tokens','115 input tokens']):
  for x,key,label,color in [(0,'one_gpu_control_baseline_gpu_ms','1 GPU','#b31b1b'),(1,'baseline_rank_max_gpu_ms','4 GPUs','#377eb8')]:
   d=S[case][key];ax.bar(x,d['mean'],color=color,width=.55,alpha=.85);ax.scatter([x+(i-2)*.035 for i in range(5)],d['values'],color='#222222',s=15,zorder=3);ax.text(x,d['mean']*1.045,f"{d['mean']:.3f} ms",ha='center',fontsize=10)
  ax.set_xticks([0,1],['1 GPU','4 GPUs']);ax.set_ylim(0,max(S[case]['one_gpu_control_baseline_gpu_ms']['mean'],S[case]['baseline_rank_max_gpu_ms']['mean'])*1.23);ax.set_title(title);ax.set_ylabel('Uninstrumented invocation latency (ms)');ax.grid(axis='y',alpha=.15)
 fig.suptitle('Same software stack; existing scheduler policy',fontsize=13);fig.tight_layout();fig.savefig(R/'one-vs-four-latency.png',dpi=190,bbox_inches='tight');plt.close(fig)
print('Saved measured charts')

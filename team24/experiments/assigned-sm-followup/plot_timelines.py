from pathlib import Path
import csv,json
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
p=Path(__file__).resolve().parent;d=p/'short';rows=list(csv.DictReader((d/'assigned.trial-04.csv').open()))
for r in rows:
 for k in ['event_no','event_type','start_ns','end_ns','duration_ns','block_id','warp_group']:r[k]=int(r[k])
o=min(r['start_ns']for r in rows if r['event_no']in(0,4));end=max(r['end_ns']for r in rows if r['event_no']in(0,4));span=(end-o)/1e6
colors={1:'#a9acb1',2:'#e6ab02',30:'#e66101',3:'#7570b3'}
fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True,gridspec_kw={'height_ratios':[2,1]});poly=[[],[]];cs=[[],[]]
for r in rows:
 n=r['event_no'];idx=None
 if r['actor']=='worker' and (n in colors or 8<=n<=28):idx=0;y=r['block_id'];c='#1b9e77'if 8<=n<=28 else colors[n]
 elif r['actor']=='scheduler'and n in(5,6):idx=1;y=r['block_id']*4+r['warp_group'];c='#377eb8'if n==6 else'#dddddd'
 if idx is None:continue
 a=(r['start_ns']-o)/1e6;b=(r['end_ns']-o)/1e6
 poly[idx].append([(a,y-.45),(b,y-.45),(b,y+.45),(a,y+.45)]);cs[idx].append(c)
for i,ax in enumerate(axes):ax.add_collection(PolyCollection(poly[i],facecolors=cs[i],edgecolors='none'));ax.set_xlim(0,span);ax.set_ylim(-1,96 if i==0 else 48)
axes[0].set_title('Short prompt, measured trial 5: assigned SM-profiler timelines\nGreen: compute · Yellow: dependency polling · Orange: block barrier · Gray: queue/load · Purple: signaling')
axes[0].set_ylabel('Worker block');axes[1].set_title('Scheduler: blue = event processing; gray = waiting for queue events');axes[1].set_ylabel('Scheduler warp\n(block × 4 + warp)');axes[1].set_xlabel('Time from first recorded actor start (ms)');fig.tight_layout();fig.savefig(p/'followup-timeline.png',dpi=190);plt.close(fig)
# Select a snapshot strictly inside the common compute interval of iteration-2
# attention tasks 107–114. Keep integer-nanosecond arithmetic throughout.
m=list(csv.DictReader((d/'assigned.trial-04-analysis/mapped-compute-tasks.csv').open()))
a=[x for x in m if x['iteration']=='2'and 107<=int(x['task_id'])<=114];assert len(a)==8
lo=max(int(x['start_ns'])for x in a);hi=min(int(x['end_ns'])for x in a);assert lo<hi;t=(lo+hi)//2;ms=(t-o)/1e6
counts=Counter()
for r in rows:
 if r['actor']=='worker'and r['event_no']!=0 and r['event_type']==0 and r['start_ns']<=t<r['end_ns']:
  counts['compute'if 8<=r['event_no']<=28 else r['name']]+=1
tr=list(csv.DictReader((d/'assigned.trial-04-analysis/task-readiness.csv').open()))
ready=sum(int(x['ready_upper_ns'])<=t<int(x['compute_start_ns'])for x in tr);possible=sum(int(x['ready_lower_ns'])<=t<int(x['compute_start_ns'])for x in tr)
assert counts['compute']==8 and counts['worker_dependency_poll']==88 and ready==possible==0
marker=[r for r in rows if r['event_no']==29][1]['start_ns'];left=(marker-o)/1e6-.2;right=ms+.18
fig,ax=plt.subplots(figsize=(6.5,2.5));pol=[];cs=[]
for r in rows:
 n=r['event_no'];a=(r['start_ns']-o)/1e6;b=(r['end_ns']-o)/1e6
 if r['actor']!='worker'or r['event_type']!=0 or n==0 or b<left or a>right:continue
 y=r['block_id'];a=max(a,left);b=min(b,right);pol.append([(a,y-.45),(b,y-.45),(b,y+.45),(a,y+.45)]);cs.append('#1b9e77'if 8<=n<=28 else colors[n])
ax.add_collection(PolyCollection(pol,facecolors=cs,edgecolors='none'));ax.set_xlim(left,right);ax.set_ylim(-1,96);ax.axvline(ms,linestyle='--',color='black',linewidth=1);ax.set_xlabel('Time from first actor start (ms)');ax.set_ylabel('Worker block');ax.set_title(f'At {ms:.3f} ms: 8 compute, 88 poll; no other ready task',fontsize=10);fig.tight_layout();fig.savefig(p/'followup-zoom.png',dpi=220);plt.close(fig)
(p/'timeline-snapshot.json').write_text(json.dumps({'time_ms':ms,'counts':dict(counts),'guaranteed_ready_unstarted_tasks':ready,'possible_ready_unstarted_tasks':possible,'iteration':2,'attention_task_ids':list(range(107,115))},indent=2)+'\n')

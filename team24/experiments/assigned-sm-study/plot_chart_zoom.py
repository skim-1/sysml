from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
p=Path(__file__).resolve().parent
rows=list(csv.DictReader((p/'assigned.csv').open()))
for r in rows:
 for k in ['event_no','start_ns','end_ns','block_id','event_type']:r[k]=int(r[k])
o=min(r['start_ns'] for r in rows if r['event_no'] in (0,4))
left,right=14.9,16.3
polys=[];cs=[]
colors={1:'#a9acb1',2:'#e6ab02',3:'#7570b3'}
for r in rows:
 n=r['event_no'];a=(r['start_ns']-o)/1e6;b=(r['end_ns']-o)/1e6
 if r['actor']!='worker' or n==0 or r['event_type']!=0 or b<left or a>right:continue
 a=max(a,left);b=min(b,right);y=r['block_id']
 polys.append([(a,y-.45),(b,y-.45),(b,y+.45),(a,y+.45)]);cs.append('#1b9e77' if 8<=n<=28 else colors[n])
fig,ax=plt.subplots(figsize=(10,3.2))
ax.add_collection(PolyCollection(polys,facecolors=cs,edgecolors='none'))
ax.set_xlim(left,right);ax.set_ylim(-1,96);ax.set_ylabel('Worker block');ax.set_xlabel('Time from first recorded actor start (ms)')
ax.set_title('Zoom: workers change phases together, then differ in readiness')
for x in [15,15.8,16]:ax.axvline(x,color='#111111',linestyle='--',linewidth=.8)
ax.legend(handles=[Patch(color='#1b9e77',label='Compute'),Patch(color='#e6ab02',label='Dependency wait + barrier'),Patch(color='#a9acb1',label='Queue wait + loading'),Patch(color='#7570b3',label='Signaling')],loc='upper center',bbox_to_anchor=(.5,-.28),ncol=4,frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(p/'assigned-timeline-zoom.png',dpi=190,bbox_inches='tight');plt.close(fig)
# Save exact counts at selected time columns; never estimate counts from pixels.
snapshots=[]
for t in [15,15.8,16,20]:
 ts=o+round(t*1e6);counts={'compute':0,'dependency_wait_and_barrier':0,'queue_wait_and_load':0,'completion_signaling':0,'outside_phase':0}
 for r in rows:
  n=r['event_no']
  if r['actor']=='worker' and n!=0 and r['event_type']==0 and r['start_ns']<=ts<r['end_ns']:
   key='compute' if 8<=n<=28 else {1:'queue_wait_and_load',2:'dependency_wait_and_barrier',3:'completion_signaling'}[n]
   counts[key]+=1
 counts['outside_phase']=96-sum(counts.values());snapshots.append({'time_ms':t,'worker_counts':counts})
(p/'chart-snapshots.json').write_text(json.dumps(snapshots,indent=2)+'\n')

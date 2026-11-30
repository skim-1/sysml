import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
P=Path(__file__).resolve().parent
s=json.loads((P/'summary.json').read_text())
plt.rcParams.update({'font.size':10,'savefig.dpi':180})
fig,ax=plt.subplots(figsize=(7,3.5))
for x,(name,r) in enumerate(s['modes'].items()):
 vals=r['samples_ms'];ax.scatter([x+(i-(len(vals)-1)/2)*.04 for i in range(len(vals))],vals,color='#226b8c',zorder=3)
 ax.errorbar([x],[r['mean_ms']],yerr=[r['sample_stdev_ms'] or 0],fmt='_',markersize=22,color='#b54b23',capsize=5)
ax.set_xticks(range(len(s['modes'])),list(s['modes']));ax.set_ylabel('Prefill + decode elapsed time (ms)');ax.set_title('One warmup excluded; dots are individual measured runs');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(P/'latency-trials.png');plt.close(fig)
if 'task_trace' not in s:raise SystemExit()
r=s['task_trace'];rows=list(csv.DictReader((P/'worker-phases.csv').open()))
segments={'compute':[],'wait':[]}
for row in rows:
 k=row['phase'];segments[k].append([(int(row['start_ns'])/1e6,int(row['worker'])),(int(row['end_ns'])/1e6,int(row['worker']))])
def timeline(path,xlim=None):
 fig,ax=plt.subplots(figsize=(10,5))
 for k,color in [('compute','#246987'),('wait','#d88726')]:ax.add_collection(LineCollection(segments[k],colors=color,linewidths=2,label=k if k=='compute' else 'dependency wait + barrier'))
 ax.set_ylim(95.8,-.8);ax.set_xlim(*(xlim or (0,r['observed_span_ms'])));ax.set_xlabel('Time since first recorded event (ms)');ax.set_ylabel('Worker block');ax.set_title('Task-aware CSV: final instrumented trial',pad=34);ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2);fig.tight_layout();fig.savefig(P/path);plt.close(fig)
timeline('worker-phases.png')
# Find the longest internally observed period with at most 8 compute workers.
sweep={}
for a,b in segments['compute']:
 sweep[a[0]]=sweep.get(a[0],0)+1;sweep[b[0]]=sweep.get(b[0],0)-1
active=0;start=None;best=(0,0);ts=sorted(sweep)
for i,t in enumerate(ts):
 active+=sweep[t]
 if i==len(ts)-1:break
 if active<=8:
  if start is None:start=t
 elif start is not None:
  if t-start>best[1]-best[0]:best=(start,t)
  start=None
if best[1]>best[0]:
 (P/'zoom-window.json').write_text(json.dumps({'start_ms':best[0],'end_ms':best[1],'selection':'longest interval with at most 8 compute workers'},indent=2))
 timeline('worker-phases-zoom.png',(max(0,best[0]-.02),best[1]+.02))
fig,ax=plt.subplots(figsize=(7,2.7));a=r['work_over_96_ms'];b=r['wait_and_barrier_over_96_ms'];c=r['remaining_unclassified_over_96_ms']
for label,width,left,color in [('Compute / 96',a,0,'#246987'),('Wait + barrier / 96',b,a,'#d88726'),('Unclassified / 96',c,a+b,'#bac3ca')]:ax.barh([0],[width],left=[left],label=label,color=color)
ax.set_yticks([]);ax.set_xlabel('Worker time normalized by 96 (ms)');ax.set_title('Accounting of the instrumented trace window; not causal attribution');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.25),ncol=3);fig.tight_layout();fig.savefig(P/'worker-time-accounting.png',bbox_inches='tight');plt.close(fig)

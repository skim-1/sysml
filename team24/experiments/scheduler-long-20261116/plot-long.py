from pathlib import Path
import json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
s=json.loads((p/'latency-summary.json').read_text())
labels=['FIFO baseline','Ready-first + cached bitmap\n+ producer priority']
fig,ax=plt.subplots(figsize=(10.5,4.3))
for y,(policy,color) in enumerate([('fifo','#177f65'),('ready_priority','#b31b1b')]):
 d=s[policy]; avg=d['mean_ms']; pct=100*(avg/s['fifo']['mean_ms']-1)
 ax.barh(y,avg,height=.5,color=color)
 ax.text(avg/2,y,f'{avg:.3f} ms',ha='center',va='center',color='white',fontsize=14,fontweight='bold')
 ax.scatter(d['trials_ms'],[y+.02*(i-2) for i in range(5)],s=18,color='black',zorder=4)
 if y:ax.text(avg+3,y,f'+{pct:.2f}%',va='center',fontsize=12)
ax.set_yticks([0,1],labels,fontsize=12);ax.invert_yaxis();ax.set_xlim(0,350)
ax.set_xlabel('Uninstrumented invocation latency (ms)',fontsize=12)
ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('A longer prompt did not remove the slowdown',fontsize=16,y=.97)
fig.text(.5,.875,'Qwen3-8B, one A100, batch 1, 115 input tokens, 3 generated tokens',ha='center',fontsize=11)
fig.text(.5,.04,'Dots: five consecutive trials per policy. Same policy implementation as the short-prompt test.',ha='center',fontsize=10)
fig.subplots_adjust(left=.30,right=.98,top=.79,bottom=.18)
fig.savefig(p/'long-policy-latency.png',dpi=180)
if (p/'long-analysis.json').exists():
 r=json.loads((p/'long-analysis.json').read_text())
 fig,ax=plt.subplots(figsize=(10.5,4.5))
 phases=[('compute','Compute','#179c78'),('dependency_poll','Dependency poll','#e6ab02'),
 ('ready_selection_and_wait','Ready selection + wait','#b31b1b'),('block_barrier','Barrier','#e66101'),
 ('queue_load','Queue/load','#a6a8ad'),('completion_signaling','Signaling','#8073ac'),('other','Other','#dedede')]
 for y,policy in enumerate(['fifo','ready_priority']):
  left=0;d=r['profiled'][policy]['mean_phase_ms_per_worker']
  for key,label,color in phases:
   v=d.get(key,0);ax.barh(y,v,left=left,height=.5,color=color,label=label if y==1 else None)
   if v>15:ax.text(left+v/2,y,f'{v:.2f}',ha='center',va='center',fontsize=12,color='white' if key in ['compute','ready_selection_and_wait'] else 'black')
   left+=v
 ax.set_yticks([0,1],labels,fontsize=12);ax.invert_yaxis()
 ax.set_xlabel('Summed worker phase time / 96 (ms), mean of five traces',fontsize=11)
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
 fig.suptitle('Long-prompt worker time accounting',fontsize=16,y=.97)
 fig.text(.5,.875,'Selection includes necessary input waiting, checks, choosing a task, and backoff.',ha='center',fontsize=11)
 ax.legend(loc='upper center',bbox_to_anchor=(.43,-.27),ncol=4,frameon=False,fontsize=10)
 fig.subplots_adjust(left=.30,right=.98,top=.79,bottom=.29)
 fig.savefig(p/'long-worker-phases.png',dpi=180)

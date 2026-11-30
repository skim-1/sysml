import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
s=json.loads((p/'gpu-run/smoke-summary.json').read_text())
policies=['fifo','ready','ready_priority']
labels=['FIFO baseline','Ready-first + bitmap','Ready-first + bitmap\n+ producer priority']
colors=['#177f65','#d18b17','#b31b1b']
fig,ax=plt.subplots(figsize=(10.5,4.5))
for y,(policy,color) in enumerate(zip(policies,colors)):
 d=s[policy]; avg=d['mean_ms'];pct=100*(avg/s['fifo']['mean_ms']-1)
 ax.barh(y,avg,height=.55,color=color,alpha=.88)
 ax.scatter(d['trials_ms'],[y+.02*(i-2) for i in range(5)],s=18,color='black',zorder=4)
 ax.text(avg/2,y,f'{avg:.3f} ms',va='center',ha='center',fontsize=13,color='white',fontweight='bold')
 if y: ax.text(avg+1.5,y,f'+{pct:.1f}%',va='center',fontsize=12)
ax.set_yticks(range(3),labels,fontsize=12)
ax.invert_yaxis(); ax.set_xlim(0,145)
ax.set_xlabel('Uninstrumented invocation latency (ms)',fontsize=12)
fig.suptitle('First scheduler experiment: one A100',fontsize=16,y=.97)
fig.text(.5,.88,'Qwen3-8B, batch 1, 36 input tokens, 3 generated tokens',ha='center',fontsize=11)
ax.spines[['top','right']].set_visible(False)
ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.text(.5,.035,'Dots: five consecutive trials per policy. Shared GPU allocation. Token outputs matched.',ha='center',fontsize=10)
fig.subplots_adjust(left=.30,right=.97,top=.80,bottom=.18)
fig.savefig(p/'gpu-run/policy-latency.png',dpi=180)
r=json.loads((p/'gpu-run/gpu-analysis.json').read_text())
fig,ax=plt.subplots(figsize=(10.5,4.5))
phases=[('compute','Compute','#179c78'),('dependency_poll','Dependency poll','#e6ab02'),
        ('ready_selection_and_wait','Ready selection + wait','#b31b1b'),
        ('block_barrier','Barrier','#e66101'),('queue_load','Queue/load','#a6a8ad'),
        ('completion_signaling','Signaling','#8073ac'),('other','Other','#dedede')]
for y,policy in enumerate(['fifo','ready_priority']):
 d=r['profiled'][policy]['mean_phase_ms_per_worker']; left=0
 for key,label,color in phases:
  value=d.get(key,0)
  ax.barh(y,value,left=left,height=.5,color=color,label=label if y==1 else None)
  if value>8:ax.text(left+value/2,y,f'{value:.2f}',ha='center',va='center',fontsize=12,color='white' if key in ['compute','ready_selection_and_wait'] else 'black')
  left+=value
ax.set_yticks([0,1],['FIFO baseline','Ready-first + bitmap\n+ producer priority'],fontsize=12)
ax.invert_yaxis();ax.set_xlim(0,135)
ax.set_xlabel('Summed worker phase time / 96 (ms), averaged over five traces',fontsize=11)
fig.suptitle('Where worker time moved in the instrumented runs',fontsize=15,y=.97)
fig.text(.5,.88,'Selection includes input waiting, counter checks, choosing a task, and backoff.',ha='center',fontsize=10.5)
ax.legend(loc='upper center',bbox_to_anchor=(.45,-.27),ncol=4,frameon=False,fontsize=10)
ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.subplots_adjust(left=.30,right=.98,top=.79,bottom=.29)
fig.savefig(p/'gpu-run/policy-phase-accounting.png',dpi=180)

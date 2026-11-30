from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;R=json.loads((P/'alternatives-analysis.json').read_text())
cases=[('4g-fifo-w96-s12','FIFO: 96 workers, 12 scheduler blocks'),('4g-bitmap-w96-s12','Published local bitmap: 96 / 12'),('4g-fifo-w96-s8','FIFO: 96 workers, 8 scheduler blocks'),('4g-fifo-w96-s4','FIFO: 96 workers, 4 scheduler blocks'),('4g-fifo-w96-s2','FIFO: 96 workers, 2 scheduler blocks'),('4g-fifo-w100-s8','FIFO: 100 workers, 8 scheduler blocks')]
fig,ax=plt.subplots(figsize=(12,5.5))
for y,(key,label) in enumerate(cases):
 d=R['initial'][key];avg=d['mean_ms'];color='#b31b1b' if 'bitmap' in key else '#237b69'
 ax.barh(y,avg,height=.60,color=color)
 ax.text(avg/2,y,f'{avg:.3f} ms',ha='center',va='center',color='white',fontsize=12,fontweight='bold')
 ax.scatter(d['trials_max_rank_ms'],[y+.025*(i-2) for i in range(5)],s=16,color='black',zorder=4)
ax.set_yticks(range(len(cases)),[x[1] for x in cases],fontsize=11);ax.invert_yaxis();ax.set_xlim(0,220)
ax.set_xlabel('Uninstrumented invocation latency: max rank per trial (ms)',fontsize=11)
fig.suptitle('Initial four-GPU scheduling experiments',fontsize=16,y=.98)
fig.text(.5,.91,'Qwen3-8B, batch 1, 115 input tokens, 3 generated tokens; five trials per configuration',ha='center',fontsize=10.5)
fig.text(.5,.025,'All trials retained. Slow first trials affect the pilot means; repeated comparisons are shown separately.',ha='center',fontsize=10)
ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.subplots_adjust(left=.33,right=.98,top=.84,bottom=.16);fig.savefig(P/'initial-four-gpu-results.png',dpi=180)
# Repeated runs display block drift instead of hiding it in one pooled mean.
fig,axes=plt.subplots(1,2,figsize=(12,4.6))
for ax,title,blocks in [(axes[0],'Fixed workers: 12 → 8 → 8 → 12 scheduler blocks',list(R['fixed_worker_repeat_blocks'].items())),
 (axes[1],'Static redistribution: baseline → 100/8 → 100/8 → baseline',list(R['static_redistribution_repeats'].items()))]:
 for i,(key,d) in enumerate(blocks):
  values=d['trials_max_rank_ms'];variant=(d.get('scheduler_blocks')==8) if ax is axes[0] else 'w100' in key
  color='#b31b1b' if variant else '#237b69'
  ax.scatter(np.arange(10)*.018+i-.081,values,s=16,color=color,alpha=.65)
  ax.scatter([i],[d['mean_ms']],s=75,marker='D',color=color,zorder=4)
 ax.set_xticks(range(4),['A1','B1','B2','A2']);ax.set_ylabel('Max-rank invocation latency (ms)',fontsize=10)
 ax.set_title(title,fontsize=10);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
fig.suptitle('Held-out comparisons: small changes, visible process-to-process variation',fontsize=14,y=.98)
fig.text(.5,.035,'A: 96 workers / 12 scheduler blocks. B: the tested alternative. Three warm-ups, ten measured trials per process.',ha='center',fontsize=10)
fig.subplots_adjust(left=.08,right=.98,wspace=.28,top=.82,bottom=.17);fig.savefig(P/'held-out-repeats.png',dpi=180)
# Profiler accounting, not the performance verdict.
fig,ax=plt.subplots(figsize=(12,5.2));phase=[('compute','Compute','#179c78'),('communication_task','Communication task','#377eb8'),('dependency_poll','Dependency poll','#e6ab02'),('ready_selection_wait','Ready selection + wait','#b31b1b'),('signaling','Signaling','#8073ac'),('queue_load','Queue/load','#a6a8ad'),('barrier','Barrier','#e66101'),('other','Other','#dedede')]
names=[('baseline','FIFO: 96 workers / 12 scheduler blocks'),('published-bitmap','Published local bitmap: 96 / 12'),('fewer-schedulers','FIFO: 96 workers / 8 scheduler blocks'),('static-redistribution','FIFO: 100 workers / 8 scheduler blocks')]
for y,(key,label) in enumerate(names):
 left=0
 for field,title,color in phase:
  v=R['profiled'][key]['phase_ms_per_worker'][field]
  ax.barh(y,v,left=left,height=.58,color=color,label=title if y==0 else None)
  if v>15:ax.text(left+v/2,y,f'{v:.1f}',ha='center',va='center',fontsize=10,color='white' if field in ['compute','ready_selection_wait'] else 'black')
  left+=v
ax.set_yticks(range(4),[x[1] for x in names],fontsize=10);ax.invert_yaxis();ax.set_xlim(0,260)
ax.set_xlabel('Phase sums / worker count (ms), averaged over four ranks and two traces',fontsize=10.5)
fig.suptitle('Assigned SM-profiler time accounting',fontsize=16,y=.98)
fig.text(.5,.91,'Selection includes necessary waiting. Instrumented durations are not uninstrumented speedup measurements.',ha='center',fontsize=10)
ax.legend(loc='upper center',bbox_to_anchor=(.38,-.22),ncol=4,frameon=False,fontsize=9.5)
ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.subplots_adjust(left=.32,right=.98,top=.84,bottom=.25);fig.savefig(P/'profiler-phase-accounting.png',dpi=180)

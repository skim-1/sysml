from pathlib import Path
import json,collections,statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;R=json.loads((P/'producer-chain-analysis.json').read_text());rows=R['local_wait_by_producer_stage']
# Where the selected local producer was during consumer polling.
parts=[('not_started_own_inputs_definitely_unfinished_ms_per_worker','Producer inputs unfinished','#e6ab02'),
('not_started_release_uncertain_ms_per_worker','Release uncertainty','#d9c27a'),
('ready_but_not_executing_ms_per_worker','Ready, not executing','#4d91bd'),
('not_started_remote_readiness_unresolved_ms_per_worker','Remote readiness unresolved','#999999'),
('producer_executing_ms_per_worker','Producer executing','#179c78'),
('producer_pre_signal_gap_ms_per_worker','Compute end to signaling','#8073ac')]
fig,ax=plt.subplots(figsize=(11.5,3.6));left=0
for key,label,color in parts:
 value=sum(r.get(key,0) for r in rows);ax.barh(0,value,left=left,height=.46,color=color,label=label)
 if value>3:ax.text(left+value/2,0,f'{value:.2f}',ha='center',va='center',fontsize=12,color='white' if key in ['producer_executing_ms_per_worker','ready_but_not_executing_ms_per_worker'] else 'black')
 left+=value
ax.set_yticks([]);ax.set_xlim(0,85);ax.set_xlabel('Consumer polling time / 96 workers, averaged over ranks and trials (ms/worker)',fontsize=11)
fig.suptitle('Why local consumers waited: producer state',fontsize=16,y=.97)
fig.text(.5,.86,'Four GPUs, 115 input tokens. A concrete unfinished producer is selected for each local wait.',ha='center',fontsize=10.5)
ax.spines[['top','right','left']].set_visible(False);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.42),ncol=3,frameon=False,fontsize=10)
fig.subplots_adjust(left=.05,right=.98,top=.72,bottom=.37);fig.savefig(P/'producer-state-breakdown.png',dpi=180)
# Chain ranking. Combine like norm/reduction stages for a compact view.
values=collections.defaultdict(list)
for trial in R['trials']:
 groups=collections.Counter()
 for stage,value in trial['selected_chain_by_stage_ms'].items():
  key='Local reductions (+ quiet)' if stage in ['attention_reduce','mlp_reduce'] else ('RMS normalization' if stage.endswith('_norm') else next((r['label'] for r in rows if r['stage']==stage),stage))
  groups[key]+=value
 values.update({k:values[k]+[v] for k,v in groups.items()})
ranked=sorted(((k,statistics.mean(v)) for k,v in values.items() if statistics.mean(v)>0),key=lambda x:x[1],reverse=True)
fig,ax=plt.subplots(figsize=(11.5,5.8));colors=['#b31b1b' if x[0]=='Attention kernel' else '#356e9a' for x in ranked]
y=np.arange(len(ranked));ax.barh(y,[v for k,v in ranked],height=.66,color=colors)
for i,(k,v) in enumerate(ranked):ax.text(v+.35,i,f'{v:.2f}',va='center',fontsize=11)
ax.set_yticks(y,[k for k,v in ranked],fontsize=11);ax.invert_yaxis();ax.set_xlim(0,50)
ax.set_xlabel('Measured duration on the selected model chain (ms), mean of five trials',fontsize=11)
fig.suptitle('Compute-chain candidates across all four GPUs',fontsize=16,y=.97)
fig.text(.5,.91,'Global dependency model: send durations set to zero; queue/resource delays omitted.',ha='center',fontsize=10.5)
fig.text(.5,.035,'This is a fixed-duration dependency bound, not proof of the observed runtime critical path.',ha='center',fontsize=10)
ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.subplots_adjust(left=.30,right=.97,top=.85,bottom=.15);fig.savefig(P/'global-compute-chain.png',dpi=180)
# Exact same-GPU examples, with no cross-clock arithmetic.
examples=json.loads((P/'selected-examples.json').read_text())
chosen=[next(x for x in examples if x['producer_stage']==s) for s in ['attention','mlp_down']]
fig,axes=plt.subplots(2,1,figsize=(12,6.2))
for ax,e in zip(axes,chosen):
 p=np.array(e['producer_record'],dtype=np.int64);c=np.array(e['consumer_record'],dtype=np.int64);origin=int(p[0]);us=lambda x:(int(x)-origin)/1000
 ax.broken_barh([(us(p[0]),us(p[1])-us(p[0]))],(.64,.25),facecolors='#179c78',label='Producer executing')
 ax.broken_barh([(us(p[4]),us(p[5])-us(p[4]))],(.64,.25),facecolors='#8073ac',label='Producer signaling envelope')
 ax.broken_barh([(us(c[2]),us(c[3])-us(c[2]))],(.15,.25),facecolors='#e6ab02',label='Consumer dependency poll')
 ax.broken_barh([(us(c[0]),us(c[1])-us(c[0]))],(.15,.25),facecolors='#356e9a',label='Consumer executing')
 ax.axvline(0,color='#666666',lw=.7);ax.axvline(us(p[1]),color='#666666',lw=.7,ls='--')
 ax.text(us(p[1])/2,.765,f"{e['producer_duration_us']:.3f} µs",ha='center',va='center',fontsize=11,color='white',fontweight='bold')
 ax.set_yticks([.765,.275],[f"{'Attention' if e['producer_stage']=='attention' else 'MLP down'} task {e['producer_task']}\nworker {e['producer_worker']}",f"{'Attention projection' if e['consumer_stage']=='attention_output' else 'MLP send'} task {e['consumer_task']}\nworker {e['consumer_worker']}"],fontsize=10)
 ax.set_xlim(min(us(c[2]),-5)-2,max(us(c[1]),us(p[5]))+3);ax.set_ylim(0,1.05)
 ax.set_title(f"GPU {e['rank']}, trial {e['trial']}, graph pass {e['iteration']}, layer {e['producer_layer']}: consumer waits during producer compute",fontsize=11,pad=8)
 ax.set_xlabel('Microseconds relative to producer execution start (same GPU clock)',fontsize=10)
 ax.spines[['top','right','left']].set_visible(False)
axes[1].legend(loc='upper center',bbox_to_anchor=(.34,-.45),ncol=2,frameon=False,fontsize=10)
fig.suptitle('Measured producer–consumer examples',fontsize=16,y=.98)
fig.subplots_adjust(left=.28,right=.98,top=.88,bottom=.20,hspace=.74)
fig.savefig(P/'producer-consumer-examples.png',dpi=180)

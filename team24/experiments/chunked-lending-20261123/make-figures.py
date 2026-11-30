"""Figures from retained trial records and assigned-profiler exports only."""
from pathlib import Path
import csv,json,re,statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

root=Path(__file__).resolve().parent
read=lambda name:json.loads((root/name).read_text())
summary=read('confirmation-summary.json');lat={r['case']:r for r in read('latency-summary.json')}
rows=summary['selected_chunk_rows']
labels={'reference':'FIFO: 100 workers / 8 schedulers','whole':'Whole-pass lending: 104 peak workers','fast':f'{rows}-row lending: 104 peak workers'}
colors={'reference':'#b31b1b','whole':'#777777','fast':'#337ebd'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
screen=['compile-reference','compile-whole','compile-chunk4','compile-chunk16','compile-chunk64']
screenlabels=['FIFO','Whole-pass lending','4-row lending','16-row lending','64-row lending']
fig,axes=plt.subplots(1,2,figsize=(13,4.6))
for i,name in enumerate(screen):
    v=lat[name]['per_invocation_max_rank_ms'];c=colors['reference'] if name=='compile-reference' else colors['whole'] if name=='compile-whole' else colors['fast']
    axes[0].scatter(v,np.full(len(v),i),color=c,alpha=.3,s=18)
    axes[0].plot(st.median(v),i,'|',color='black',markersize=14)
    axes[0].annotate(f'{st.median(v):.3f}',(max(v),i),xytext=(4,0),textcoords='offset points',va='center',fontsize=9)
axes[0].set(yticks=range(5),yticklabels=screenlabels,title='Screening: 30 invocations per process',xlabel='Maximum-rank CUDA-event duration (ms)')
axes[0].invert_yaxis();axes[0].margins(x=.17)
for i,kind in enumerate(['reference','whole','fast']):
    v=summary['arms'][kind]['process_medians_ms'];axes[1].scatter(v,[i]*len(v),color=colors[kind],s=45)
    axes[1].plot(st.median(v),i,'|',color='black',markersize=18)
    axes[1].annotate(f'{st.median(v):.3f}',(max(v),i),xytext=(5,0),textcoords='offset points',va='center',fontsize=9)
axes[1].set(yticks=range(3),yticklabels=['FIFO','Whole-pass lending',f'{rows}-row lending'],title='Four fresh processes per arm',xlabel='Process median invocation duration (ms)',ylim=(2.6,-.6))
axes[1].margins(x=.18)
for ax in axes:ax.grid(axis='x',alpha=.2)
fig.suptitle('Chunked lending: four A100s, identical tensor tasks')
fig.tight_layout();fig.savefig(root/'latency-results.png',dpi=180);fig.savefig(root/'latency-results.pdf');plt.close(fig)

samples=[]
for name,row in lat.items():
    for i,value in enumerate(row['per_invocation_max_rank_ms']):samples.append(dict(case=name,measured_invocation=i,max_rank_ms=value,holdout=name.startswith('repeat-')))
with (root/'measured-invocations.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(samples[0]));w.writeheader();w.writerows(samples)

profile=read('profile-accounting.json')
cases=[c for c in ['profile-reference','profile-whole','profile-fast'] if any(r['case']==c for r in profile)]
keys=['compute','communication','dependency_poll','block_barrier','completion_signaling','queue_load','other']
palette=['#159f7d','#337ebd','#e6ad00','#e87500','#8070b5','#a3a7ad','#eeeeee']
fig,ax=plt.subplots(figsize=(11,4.5))
for i,case in enumerate(cases):
    rr=[r for r in profile if r['case']==case];assert len(rr)==4;left=0
    for key,color in zip(keys,palette):
        value=st.mean(r['unclassified_ms_per_worker'] if key=='other' else r['phases_ms_per_worker'].get(key,0) for r in rr)
        ax.barh(i,value,left=left,color=color,label=key.replace('_',' ') if i==0 else None)
        if value>8:ax.text(left+value/2,i,f'{value:.1f}',ha='center',va='center')
        left+=value
ax.set(yticks=range(len(cases)),yticklabels=['FIFO' if c=='profile-reference' else 'Whole-pass lending' if c=='profile-whole' else f'{rows}-row lending' for c in cases],xlabel='Mean recorded milliseconds per nominal worker across four ranks',title='Worker phase accounting: separate instrumented invocations')
ax.invert_yaxis();ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=4,frameon=False,fontsize=9)
fig.subplots_adjust(left=.17,right=.99,top=.86,bottom=.31);fig.savefig(root/'worker-phase-accounting.png',dpi=180);plt.close(fig)

if (root/'profile-comparison.json').exists():
    comp=read('profile-comparison.json');fig,ax=plt.subplots(figsize=(9.5,5.1))
    for case in cases:
        kind=case.removeprefix('profile-');v=np.sort([r[case]['ready_to_compute_us'] for r in comp['startup_witnesses']])
        assert (v>0).all()
        short={'reference':'FIFO','whole':'Whole-pass lending','fast':f'{rows}-row lending'}[kind]
        ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=short,color=colors[kind],linewidth=2)
    ax.set(xscale='log',xlabel='Confirmed input readiness to matched send execution (µs, log scale)',ylabel='Fraction of 272 matched sends',ylim=(0,1.04))
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,frameon=False,fontsize=10);ax.grid(alpha=.2)
    fig.suptitle('Earlier handoff reduces first-send admission delay',y=.98)
    fig.text(.5,.015,'One instrumented invocation per arm. Concurrent delays are not additive runtime savings.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.09,right=.99,top=.84,bottom=.18);fig.savefig(root/'lender-startup.png',dpi=180);fig.savefig(root/'lender-startup.pdf');plt.close(fig)

phasecolors=['#eeeeee','#a3a7ad','#e6ad00','#e87500','#159f7d','#337ebd','#8070b5','#9a681e']
fig,axes=plt.subplots(4,len(cases),figsize=(6*len(cases),8.5),squeeze=False)
for col,case in enumerate(cases):
    for rank in range(4):
        with np.load(root/'evidence'/case/f'block-timeline-rank{rank}.npz') as data:
            states=data['states'];width=states.shape[1]*int(data['sample_ns'])/1e6
        ax=axes[rank,col];ax.imshow(states,aspect='auto',interpolation='nearest',origin='lower',extent=(0,width,0,states.shape[0]),vmin=0,vmax=7,cmap=ListedColormap(phasecolors))
        ax.set_ylabel(f'GPU {rank}\nWorker block')
        if rank==0:ax.set_title('FIFO' if case=='profile-reference' else 'Whole-pass lending' if case=='profile-whole' else f'{rows}-row lending')
        if rank==3:ax.set_xlabel('ms from this rank’s first recorded actor')
fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(phasecolors,['Other','Queue/load','Dependency poll','Block barrier','Compute task','Communication task','Signaling','Nested local guard'])],loc='lower center',ncol=4,frameon=False,fontsize=9)
fig.suptitle('Assigned SM profiler: one row per worker; separate GPU clocks; 50 µs sampling')
fig.tight_layout(rect=(0,.07,1,.96));fig.savefig(root/'worker-timelines.png',dpi=160);plt.close(fig)

# Native assigned-profiler JSON exports are small enough to retain locally.
rolecolors={'scheduler_queue_wait':'#e6ad00','scheduler_event_processing':'#337ebd','scheduler_lent_to_compute':'#159f7d','lending_epoch_bound_wait':'#e87500'}
fig,axes=plt.subplots(2,len(cases),figsize=(6*len(cases),6.6),squeeze=False)
for col,case in enumerate(cases):
    raw=read('evidence/'+case+'/assigned.rank0.trial-00.scheduler.json')['traceEvents'];open_ranges={};ranges=[]
    for event in raw:
        if event.get('ph') not in ['B','E']:continue
        match=re.fullmatch(r'block_(\d+)_group_0',str(event.get('tid','')))
        if not match:continue
        kind=event['name'].rsplit('_',1)[0]
        if kind not in rolecolors:continue
        key=(event['pid'],event['tid'],event['name'])
        if event['ph']=='B':assert key not in open_ranges;open_ranges[key]=event['ts']
        else:
            a=open_ranges.pop(key);b=event['ts'];assert b>=a
            ranges.append((int(match.group(1))-100,a/1000,(b-a)/1000,kind))
    assert not open_ranges
    for panel in range(2):
        ax=axes[panel,col]
        for block,a,d,kind in ranges:ax.broken_barh([(a,d)],(block+.08,.84),facecolors=rolecolors[kind],edgecolors='none')
        ax.set(ylim=(0,8),yticks=np.arange(8)+.5,yticklabels=np.arange(8),ylabel='Scheduler CTA',xlabel='ms from this scheduler trace’s origin')
        if panel==0:ax.set_title('FIFO' if case=='profile-reference' else 'Whole-pass lending' if case=='profile-whole' else f'{rows}-row lending')
        else:ax.set_xlim(0,2)
fig.legend(handles=[Patch(color=c,label=n) for n,c in zip(['OS queue wait (warp 0)','OS dispatch (warp 0)','Borrowed worker role (full CTA)','Endpoint wait'],rolecolors.values())],loc='lower center',ncol=4,frameon=False,fontsize=9)
fig.suptitle('GPU 0 scheduler blocks: full trace and first 2 ms; worker role includes dependency waits')
fig.tight_layout(rect=(0,.08,1,.95));fig.savefig(root/'scheduler-roles.png',dpi=160);plt.close(fig)
print('Saved latency, worker phases/timelines, scheduler roles and matched-send figures.')

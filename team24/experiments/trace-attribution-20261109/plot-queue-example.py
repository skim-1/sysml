from pathlib import Path
import numpy as np,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;s=json.load(open(P/'final-summary.json'))['4g-short']['largest_same_queue_example'];r,t=s['rank'],s['trial'];z=np.load(P/f'4g-short-r{r}-t{t}-mapped.npz');a=z['tasks'];it=s['iteration']-1;h=s['blocked_head_task'];tail=s['ready_tail_task'];x=a[it,h];y=a[it,tail];origin=int(a[:,2:,0].min());hl=origin+round(s['overlap_start_ms']*1e6);hr=origin+round(s['overlap_end_ms']*1e6);zero=int(x[2]);us=lambda q:(q-zero)/1000
fig,ax=plt.subplots(figsize=(12,1.65));plt.rcParams['font.family']='DejaVu Sans'
ax.broken_barh([(us(x[2]),(x[3]-x[2])/1000)],(.65,.30),facecolors='#e6ab02')
ax.broken_barh([(us(x[0]),(x[1]-x[0])/1000)],(.65,.30),facecolors='#377eb8')
# Tail is ready but unstarted. No execution is imputed while it waits.
ax.broken_barh([(us(hl),(y[0]-hl)/1000)],(.15,.30),facecolors='white',edgecolors='#b31b1b',hatch='///')
ax.broken_barh([(us(y[0]),(y[1]-y[0])/1000)],(.15,.30),facecolors='#377eb8')
ax.axvspan(us(hl),us(hr),color='#b31b1b',alpha=.18)
ax.set_yticks([.8,.3],[f'Earlier task {h}',f'Later task {tail}'],fontsize=13)
ax.set_xlim(us(hl)-3,us(y[1])+1);ax.set_ylim(0,1.05);ax.set_xlabel('Time (µs). Yellow: input wait; hatched: ready but waiting; blue: executing.',fontsize=12,labelpad=1);ax.tick_params(axis='x',labelsize=11,pad=1)
ax.set_title(f'Worker {s["worker"]}: ready work waits behind a blocked task (shaded: {s["duration_us"]:.3f} µs)',fontsize=13,pad=4)
for sp in ['top','right','left']:ax.spines[sp].set_visible(False)
ax.tick_params(axis='y',length=0);fig.tight_layout(pad=.4);fig.savefig(P/'queue-head-example.png',dpi=200,bbox_inches='tight');plt.close(fig)
print(s)

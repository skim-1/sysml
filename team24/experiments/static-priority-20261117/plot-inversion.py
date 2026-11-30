from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
P=Path(__file__).resolve().parent;G=json.loads((P.parent/'trace-attribution-20261109/graphs/four-long-task_graph_0.json').read_text());tasks=G['all_tasks'];pp=[t for t,x in enumerate(tasks) if x['trigger_event']==tasks[114]['dependent_event']]
a=np.load(P/'profile-analysis/static_critical-r0-mapped.npz')['tasks'];d=a[:,306,3]-a[:,306,2];it=int(np.argmin(abs(d-np.median(d))))
fig,axes=plt.subplots(2,1,figsize=(10,5.3),layout='constrained',sharex=True);low=0;high=0;colors={'poll':'#e5ad00','send':'#3b80b7','reduce':'#199b78'};evidence={}
for ax,policy,label in zip(axes,['fifo','static_critical'],['FIFO','Critical-path priority']):
 A=np.load(P/'profile-analysis'/f'{policy}-r0-mapped.npz')['tasks'];origin=A[it,pp,5].max();vals={}
 for t,y in [(114,1),(306,0)]:
  ps,pe,cs,ce=[(int(A[it,t,k])-int(origin))/1000 for k in [2,3,0,1]]
  ax.broken_barh([(ps,pe-ps)],(y-.22,.44),facecolors=colors['poll']);ax.broken_barh([(cs,ce-cs)],(y-.22,.44),facecolors=colors['send' if t==114 else 'reduce']);low=min(low,ps);high=max(high,ce);vals[t]=[ps,pe,cs,ce]
 ax.axvline(0,color='black',linestyle='--',linewidth=1);ax.set_yticks([0,1],['Reduction 306','Send 114']);ax.set_ylim(-.6,1.6);ax.set_title(label+' — GPU 0, worker 16',loc='left',fontsize=11);ax.spines[['top','right']].set_visible(False)
 evidence[policy]={'pass':it+1,'coordinates_relative_to_send_release_bound_us':vals}
axes[-1].set_xlim(low-8,high+15);axes[-1].set_xlabel('µs relative to send 114’s local-input release upper bound in each run')
fig.suptitle('Priority ordering moves a remote-dependent reduction ahead of an outbound send',fontsize=12)
fig.legend(handles=[Patch(color=colors['poll'],label='Dependency poll'),Patch(color=colors['send'],label='Send execution'),Patch(color=colors['reduce'],label='Reduction execution')],loc='outside lower center',ncol=3,frameon=False)
fig.savefig(P/'send-reduction-inversion.png',dpi=180);plt.close(fig);(P/'inversion-plot-coordinates.json').write_text(json.dumps(evidence,indent=2)+'\n');print('Plotted pass',it+1)

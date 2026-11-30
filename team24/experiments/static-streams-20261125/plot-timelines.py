"""Plot sampled worker states derived from the assigned SM-profiler CSV."""
from pathlib import Path
import sys,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
p=Path(sys.argv[1]);base=p/'evidence'
colors=['#ececec','#a3a7ad','#e6ad00','#e87500','#159f7d','#337ebd','#8070b5','#e6ad00']
fig,axes=plt.subplots(4,3,figsize=(16,8),sharey=True)
for col,name in enumerate(['profile-reference','profile-stable','profile-candidate']):
 for rank in range(4):
  f=base/name/f'block-timeline-rank{rank}.npz'
  if not f.exists():raise FileNotFoundError(f)
  with np.load(f) as data:
   states=data['states'];span=states.shape[1]*float(data['sample_ns'])/1e6
  ax=axes[rank,col];ax.imshow(states,cmap=ListedColormap(colors),vmin=0,vmax=7,origin='lower',aspect='auto',interpolation='nearest',extent=(0,span,0,states.shape[0]))
  ax.set_title(['Rotating incumbent','Stable queue control','Selected candidate'][col]+f' — GPU {rank}',fontsize=10)
  if col==0:ax.set_ylabel('Worker block')
  if rank==3:ax.set_xlabel('Milliseconds from this rank’s first actor')
legend=[Patch(color=colors[i],label=label) for i,label in [(4,'Compute'),(5,'Communication'),(2,'Dependency poll'),(3,'Block barrier'),(1,'Queue/load'),(6,'Signaling issue'),(0,'Other')]]
fig.legend(handles=legend,ncol=4,loc='lower center',bbox_to_anchor=(.5,.015),frameon=False)
fig.suptitle('Assigned SM profiler: worker timelines (50 µs samples)',fontsize=14)
fig.tight_layout(rect=(0,.10,1,.96));fig.savefig(p/'worker-timelines.png',dpi=170);fig.savefig(p/'worker-timelines.pdf');print('Saved sampled worker timelines')

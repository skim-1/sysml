"""Render retained assigned-profiler block timelines; no clock cross-alignment."""
from pathlib import Path
import sys,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
p=Path(sys.argv[1]);names=['profile-reference','profile-candidate']
labels=['Original FIFO', 'Compiled send-order plan' if p.name.startswith('compiler') else 'Zero-lending split runtime']
palette=['#eeeeee','#a3a7ad','#e6ad00','#e87500','#159f7d','#337ebd','#8070b5','#9a681e']
fig,axes=plt.subplots(4,2,figsize=(12,8.8),squeeze=False)
for c,name in enumerate(names):
    for r in range(4):
        with np.load(p/'evidence'/name/f'block-timeline-rank{r}.npz') as d:
            states=d['states'];width=states.shape[1]*int(d['sample_ns'])/1e6
        ax=axes[r,c];ax.imshow(states,origin='lower',aspect='auto',interpolation='nearest',
             extent=(0,width,0,states.shape[0]),vmin=0,vmax=7,cmap=ListedColormap(palette))
        ax.set(xlim=(0,195),ylabel=f'GPU {r}\nWorker block')
        if r==0:ax.set_title(labels[c])
        if r==3:ax.set_xlabel('ms from this rank’s own first recorded actor')
fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(palette,['Other','Queue/load','Dependency poll','Block barrier','Compute task','Communication task','Signaling','Local guard (inside poll)'])],
           loc='lower center',ncol=4,frameon=False,fontsize=9)
fig.suptitle('Assigned SM profiler: one row per worker; 50 µs sampling; GPU clocks are not aligned')
fig.tight_layout(rect=(0,.07,1,.96));fig.savefig(p/'worker-timelines.png',dpi=160);plt.close(fig)
print('Saved',p/'worker-timelines.png')

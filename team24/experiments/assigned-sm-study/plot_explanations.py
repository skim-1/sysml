from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
p=Path(__file__).resolve().parent
s=json.loads((p/'analysis.json').read_text())
fig,ax=plt.subplots(1,2,figsize=(10,3.4),gridspec_kw={'width_ratios':[1,1.7]})
for i,k in enumerate(['baseline','profiled']):
 t=s[k]['trials_ms'];ax[0].scatter([i-.08,i,i+.08],t,color=['#3366aa','#a65d23'][i],s=35)
 ax[0].text(i,s[k]['mean_ms']+.7,f"{s[k]['mean_ms']:.3f}",ha='center')
ax[0].set_xticks([0,1],['Without tracing','Assigned profiler']);ax[0].set_ylabel('CUDA-event invocation latency (ms)');ax[0].set_ylim(95,108);ax[0].set_title('Three measured runs per mode')
vals=[68.104711,32.5154496667,.5703306667,1.355402,2.6229706667]
labels=['Compute','Dependency wait + barrier','Queue wait + loading','Completion signaling','Unclassified']
colors=['#1b9e77','#e6ab02','#a9acb1','#7570b3','#e8e8e8']
left=0
for v,c in zip(vals,colors):ax[1].barh([0],[v],left=left,color=c);left+=v
ax[1].set_xlim(0,110);ax[1].set_yticks([]);ax[1].set_xlabel('Aggregate worker time ÷ 96 (ms)');ax[1].set_title('105.169 ms recorded span: time accounting')
ax[1].legend([Patch(facecolor=c) for c in colors],labels,loc='upper center',bbox_to_anchor=(.5,-.25),ncol=2,frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(p/'assigned-results.png',dpi=190,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,2.5))
for y,name in enumerate(['Worker 0','Worker 1','Worker 2']):
 ax.barh(y,6,left=0,color='#1b9e77' if y==0 else '#e6ab02',height=.6)
 ax.text(3,y,'A: compute' if y==0 else 'Waiting for A',ha='center',va='center',fontsize=10)
 ax.barh(y,3,left=6,color='#1b9e77',height=.6);ax.text(7.5,y,['B','C','D'][y],ha='center',va='center')
ax.set_yticks([0,1,2],['Worker 0','Worker 1','Worker 2']);ax.invert_yaxis();ax.set_xlim(0,9);ax.set_xticks(range(10));ax.set_xlabel('Time (ms)');ax.set_title('Illustrative example: A must finish before B, C, or D can start')
fig.tight_layout();fig.savefig(p/'worker-example.png',dpi=190);plt.close(fig)

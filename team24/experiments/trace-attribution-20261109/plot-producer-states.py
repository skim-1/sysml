"""Four-GPU local-input waiting, partitioned by a selected producer's progress."""
from pathlib import Path
import csv,statistics,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
rows=list(csv.DictReader((P/'producer-progress.csv').open()))
fields=['last_producer_not_started_ms','last_producer_running_ms','last_producer_pre_signal_gap_ms']
vals=[[statistics.mean(float(r[k])for r in rows if int(r['gpus'])==4 and r['case']==c)for k in fields]for c in ['short','long']]
base=json.load(open(P/'attribution-summary.json'))['means']
for c,v in zip(['short','long'],vals):assert abs(sum(v)-base[f'4g-{c}']['poll_local_unfinished_ms'])<1e-6
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':17,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
fig,ax=plt.subplots(figsize=(12,2.65));fig.subplots_adjust(left=.135,right=.95,top=.91,bottom=.43)
colors=['#d9a441','#1b9e77','#7570b3'];labels=['Not started','Executing','Before signaling']
for y,v in enumerate(vals):
 left=0
 for k,(d,col)in enumerate(zip(v,colors)):
  ax.barh(y,d,left=left,color=col,height=.58,label=labels[k]if y==0 else None)
  if k<2:ax.text(left+d/2,y,f'{d:.3f}',ha='center',va='center',fontsize=17,color='black')
  left+=d
 ax.text(left+1.0,y,f'{left:.3f}',ha='left',va='center',fontsize=17)
 # Label the narrow pre-signaling category with a short leader.
 ax.annotate(f'{v[2]:.3f}',xy=(left-v[2]/2,y-.29),xytext=(left-3,y-.58),fontsize=15,ha='center',arrowprops={'arrowstyle':'-','color':colors[2],'lw':1})
ax.set_yticks([0,1],['36 tokens','115 tokens']);ax.invert_yaxis();ax.set_xlim(0,93);ax.set_ylim(1.55,-.72);ax.tick_params(axis='y',length=0);ax.tick_params(axis='x',labelsize=14);ax.set_xticks([0,20,40,60,80]);ax.set_xlabel('Normalized consumer wait (ms per worker)',fontsize=17,labelpad=3)
fig.legend(loc='lower center',bbox_to_anchor=(.53,.015),ncol=3,frameon=False,fontsize=17)
fig.savefig(P/'producer-state-waits.png',dpi=200);fig.savefig(P/'producer-state-waits.pdf');plt.close(fig)
(P/'producer-state-chart-data.json').write_text(json.dumps({'scope':'Four GPUs, 20 rank traces per prompt, sums of consumer worker wait/96 averaged across ranks and trials','fields':fields,'short':vals[0],'long':vals[1],'interpretation':'Selected witness producer maximizes signaling-start. Unstarted may include own dependency waits. These are consumer-worker time categories, not producer residence or recoverable wall time.'},indent=2)+'\n')
print(vals)

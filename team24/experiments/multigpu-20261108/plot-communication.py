from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;d=json.load(open(P/'communication-analysis.json'))['cases']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(9,3.8))
ax=axes[0];send=[d[c]['send_ms_per_worker_per_graph']for c in ['short','long']];reduce=[d[c]['reduce_ms_per_worker_per_graph']for c in ['short','long']]
ax.bar([0,1],send,color='#377eb8',label='Send/quiet/signal task');ax.bar([0,1],reduce,bottom=send,color='#1b9e77',label='Local reduction task')
for i,(a,b)in enumerate(zip(send,reduce)):ax.text(i,a+b+.035,f'{a+b:.3f}',ha='center')
ax.set_xticks([0,1],['36 tokens','115 tokens']);ax.set_ylim(0,1.8);ax.set_ylabel('ms / worker / graph');ax.set_title('Communication-associated task code');ax.legend(fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.20),frameon=False)
ax=axes[1];left=[0.,0.]
for key,label,color in [('poll_before_other_compute','Other compute next','#1b9e77'),('poll_before_send','Send task next','#377eb8'),('poll_before_reduce','Local reduction next','#e6ab02')]:
 vals=[d[c]['mean_worker_ms'][key]/d[c]['graph_executions']for c in ['short','long']];ax.barh([0,1],vals,left=left,color=color,label=label);left=[a+b for a,b in zip(left,vals)]
ax.set_yticks([0,1],['36 tokens','115 tokens']);ax.invert_yaxis();ax.set_xlim(0,6);ax.set_xlabel('Polling ms / worker / graph');ax.set_title('Which task follows a poll?');ax.legend(fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.20),frameon=False)
fig.tight_layout();fig.savefig(P/'communication-and-waiting.png',dpi=190,bbox_inches='tight');plt.close(fig)

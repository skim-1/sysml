from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent;s=json.loads((p/'dependency-analysis.json').read_text())
fig,ax=plt.subplots(1,2,figsize=(10,3.3),gridspec_kw={'width_ratios':[1.35,1]})
labels=['Work ÷ 96','Dependency chain','Recorded span'];vals=[s['work_bound_ms'],s['critical_path_bound_ms'],s['recorded_span_ms']]
ax[0].barh(labels,vals,color=['#1b9e77','#e6ab02','#377eb8']);ax[0].invert_yaxis();ax[0].set_xlim(0,120);ax[0].set_xlabel('Milliseconds');ax[0].set_title('A tighter bound for this recorded execution')
for i,v in enumerate(vals):ax[0].text(v+.8,i,f'{v:.3f}',va='center')
ax[1].bar([0,1],[88,32],label='Dependency wait + barrier',color='#e6ab02')
ax[1].bar([0,1],[8,64],bottom=[88,32],label='Compute',color='#1b9e77')
ax[1].set_xticks([0,1],['16.0 ms','20.0 ms']);ax[1].set_ylim(0,110);ax[1].set_ylabel('Worker blocks');ax[1].set_title('No ready, unstarted task at either snapshot')
ax[1].legend(loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(p/'dependency-results.png',dpi=190,bbox_inches='tight');plt.close(fig)

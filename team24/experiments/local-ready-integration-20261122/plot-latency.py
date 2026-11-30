from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent;rows=json.loads((p/'latency-summary.json').read_text())
fig,ax=plt.subplots(figsize=(8.5,3.5));labels=['FIFO + readiness fix','Dynamic + fix\nfresh compile','Dynamic + fix\nfresh-process reuse'];med=[r['median_max_rank_ms'] for r in rows]
ax.barh(labels,med,color=['#666666','#b31b1b','#d46c6c']);ax.set_xlim(0,205);ax.invert_yaxis();ax.set_xlabel('Invocation latency (ms): median of per-call maximum GPU duration')
for i,r in enumerate(rows):
 ax.plot([r['min_max_rank_ms'],r['max_max_rank_ms']],[i,i],color='black',linewidth=2)
 ax.text(r['max_max_rank_ms']+1,i,f'{med[i]:.2f} ms',va='center',fontsize=10)
ax.set_title('4 GPUs · 115-token prompt · 20 measured calls per process');fig.tight_layout();fig.savefig(p/'latency-comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)

from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent;s=json.loads((p/'selected-snapshots.json').read_text())
rows=[[('Short'if r['case']=='short'else'Long')+' #5',f"{r['iteration']} / {r['layer']+1}",f"{r['time_ms']:.3f}",str(r['compute']),str(r['wait_attention']),str(r['wait_projection']),str(r['wait_normalization'])]for r in s]
fig,ax=plt.subplots(figsize=(6.5,2.5));ax.axis('off');tab=ax.table(cellText=rows,colLabels=['Case / trial','Iter / layer','Time (ms)','Compute','Wait: A','Wait: P','Wait: N'],loc='center',cellLoc='center',colWidths=[.17,.15,.15,.13,.13,.13,.14]);tab.auto_set_font_size(False);tab.set_fontsize(8.5);tab.scale(1,1.35)
for (r,c),x in tab.get_celld().items():
 x.set_edgecolor('#dddddd');x.set_linewidth(.5)
 if r==0:x.set_facecolor('#dfe8f1')
 elif r>4:x.set_facecolor('#f3f5f7')
ax.set_title('Additional attention-stage timestamps from the saved traces',fontsize=10,pad=13);fig.tight_layout();fig.savefig(p/'timestamp-table.png',dpi=240,bbox_inches='tight');plt.close(fig)

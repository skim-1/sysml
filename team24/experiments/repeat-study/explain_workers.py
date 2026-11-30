"""A labeled toy timeline and three real worker rows, derived from saved CSV."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
P=Path(__file__).resolve().parent
rows=list(csv.DictReader((P/'tasks.csv').open()));origin=int(rows[0]['begin_ts'])
blue='#246987';orange='#e5a044';gray='#eef1f4'
fig,(a,b)=plt.subplots(2,1,figsize=(10,5.8),gridspec_kw={'height_ratios':[1,1]})
for j in range(3):
 if j:
  a.barh(j,6,left=0,height=.65,color=orange);a.text(3,j,'wait for A',ha='center',va='center',fontsize=11)
 else:
  a.barh(j,6,left=0,height=.65,color=blue);a.text(3,j,'A: make the input',ha='center',va='center',color='white',fontsize=11)
 a.barh(j,3,left=6,height=.65,color=blue);a.text(7.5,j,['B','C','D'][j]+': use the input',ha='center',va='center',color='white',fontsize=10)
a.set_yticks([0,1,2],['Worker 0','Worker 1','Worker 2']);a.invert_yaxis();a.set_xlim(0,9);a.set_xticks([0,3,6,9]);a.set_xlabel('Time (ms)');a.set_title('A. Simple example (made-up times): A must finish before B, C, and D',loc='left',fontsize=12,pad=10)
a.axvline(6,color='#555',linestyle='--',linewidth=.8)
selected=[1,0,8];labels=['Block 1 (task 2)','Block 0 (task 3)','Block 8 (task 11)'];lo,hi=74.530,74.680
for j,w in enumerate(selected):
 b.barh(j,(hi-lo)*1000,left=0,height=.65,color=gray)
 for r in rows:
  if int(r['block_idx'])!=w:continue
  k=int(r['task_type_id'])
  if k!=205 and not 101<=k<=121:continue
  start=(((int(r['begin_ts'])-origin+2**31)%2**32)-2**31)/1e6;end=start+int(r['duration_ns'])/1e6
  if end<=lo or start>=hi:continue
  b.barh(j,(min(end,hi)-max(start,lo))*1000,left=(max(start,lo)-lo)*1000,height=.65,color=orange if k==205 else blue)
 b.text(50,j,['computing embedding','waiting for embedding','waiting for normalization'][j],ha='center',va='center',fontsize=10,color='white' if j==0 else '#222')
b.set_yticks([0,1,2],labels);b.invert_yaxis();b.set_xlim(0,(hi-lo)*1000);b.set_xticks([0,50,100,150],['74.530','74.580','74.630','74.680']);b.set_xlabel('Time since first recorded event (ms)');b.set_title('B. Actual CSV: 3 selected worker blocks out of 96 (iteration 6)',loc='left',fontsize=12,pad=10)
b.axvline((74.600-lo)*1000,color='#555',linestyle='--',linewidth=.8)
fig.legend(handles=[Patch(color=blue,label='Compute'),Patch(color=orange,label='Dependency wait + barrier')],loc='lower center',ncol=2,frameon=False,fontsize=11)
fig.subplots_adjust(left=.24,right=.98,top=.93,bottom=.13,hspace=.8)
fig.savefig(P/'workers-explained.png',dpi=200,bbox_inches='tight',pad_inches=.15)
(P/'workers-explained-data.json').write_text(json.dumps({'toy':{'task_A_ms':6,'tasks_B_C_D_ms_each':3,'workers':3,'aggregate_compute_worker_ms':15,'work_over_workers_ms':5,'critical_path_ms':9,'normalized_wait_ms':4},'actual':{'selected_blocks':selected,'window_ms':[lo,hi],'snapshot_ms':74.600,'source':'tasks.csv'}},indent=2)+'\n')

import json,collections,numpy as np
from pathlib import Path
P=Path('outputs/trace-attribution-20261109');G=[json.load(open(P/'graphs'/f'four-long-task_graph_{r}.json')) for r in range(4)];pr=collections.defaultdict(list)
for r,g in enumerate(G):
 for t,x in enumerate(g['all_tasks'][2:],2):pr[x['trigger_event']].append((r,t))
for trial in range(1,6):
 A=[np.load(P/f'4g-long-r{r}-t{trial}-mapped.npz')['tasks'] for r in range(4)]
 d=np.full((4,4),np.inf);np.fill_diagonal(d,0)
 for r,g in enumerate(G):
  for t,x in enumerate(g['all_tasks'][2:],2):
   if not x['dependent_event']&0x1e00000000000000:continue
   for s,j in pr[x['dependent_event']]:
    d[r,s]=min(d[r,s],int((A[r][:,t,3]-A[s][:,j,0]).min()))
 for k in range(4):d=np.minimum(d,d[:,k,None]+d[None,k,:])
 print(trial,'diag',d.diagonal(),'offset intervals to GPU0',[(float(-d[r,0])/1e3,float(d[0,r])/1e3) for r in range(4)],flush=True)

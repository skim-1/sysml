"""Train once on prior FIFO trials 1-3; validate both precomputed schedules."""
from pathlib import Path
import importlib.util,json,numpy as np,time
P=Path(__file__).resolve().parent;S=P.parent/'trace-attribution-20261109'
module=P.parents[1]/'work/mirage/python/mirage/mpk/dispatch_order.py'
spec=importlib.util.spec_from_file_location('dispatch_order',module);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
G=[json.loads((S/'graphs'/f'four-long-task_graph_{r}.json').read_text()) for r in range(4)]
profile={'world_size':4,'workers':96,'training':'Prior baseline FIFO trials 1-3, all 17 graph passes. Per-task median compute duration; send weight zero because receiver-arrival duration is unmeasured. Trials 4-5 are not used for training.','ranks':[]}
compact=[]
for r,g in enumerate(G):
 A=np.concatenate([np.load(S/f'4g-long-r{r}-t{t}-mapped.npz')['tasks'] for t in [1,2,3]])
 weights=np.median(A[:,:,1]-A[:,:,0],axis=0).astype(np.int64);weights[:2]=0
 for t,x in enumerate(g['all_tasks']):
  if x['task_type']==301:weights[t]=0
 profile['ranks'].append({'graph_sha256':m.graph_fingerprint(g),'duration_ns':weights.tolist()});compact.append(m.compact_graph(g,weights))
(P/'training-profile.json').write_text(json.dumps(profile,separators=(',',':'))+'\n')
checks={}
for policy in ['static_control','static_critical']:
 start=time.monotonic();maps,audit=m.build_orders(compact,96,priority=policy=='static_critical');audit['planner_seconds']=time.monotonic()-start
 (P/f'{policy}-plan.json').write_text(json.dumps(dict(audit,maps=maps),separators=(',',':'))+'\n');checks[policy]=audit;print(policy,json.dumps(audit),flush=True)
# Independent expanded-edge cycle test: original task dependencies plus the
# proposed per-worker FIFO edges. Event nodes are constructed separately.
from collections import defaultdict,deque
for policy in ['static_control','static_critical']:
 maps=json.loads((P/f'{policy}-plan.json').read_text())['maps'];n=len(maps[0]);edges=defaultdict(list);degree=defaultdict(int);nodes=set();producers=defaultdict(list)
 for r,g in enumerate(G):
  for t,x in enumerate(g['all_tasks'][2:],2):producers[x['trigger_event']].append((r,t))
 def edge(a,b):edges[a].append(b);degree[b]+=1;nodes.update([a,b])
 for r,g in enumerate(G):
  for t,x in enumerate(g['all_tasks'][2:],2):
   nodes.add((r,t))
   if x['dependent_event']!=m.INVALID:
    for producer in producers[x['dependent_event']]:edge(producer,(r,t))
  for w in range(96):
   q=maps[r][2+w::96]
   for a,b in zip(q,q[1:]):edge((r,a),(r,b))
 q=deque(v for v in nodes if degree[v]==0);seen=0
 while q:
  v=q.popleft();seen+=1
  for child in edges[v]:
   degree[child]-=1
   if degree[child]==0:q.append(child)
 assert seen==len(nodes),(policy,seen,len(nodes))
 checks[policy]['independent_expanded_dependency_plus_fifo_dag_check']=True
 print('INDEPENDENT_DAG_PASS',policy,seen,flush=True)
(P/'cpu-validation.json').write_text(json.dumps(checks,indent=2)+'\n')

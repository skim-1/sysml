"""Fixed-duration one-pass DAG bound including FIFO resource-order edges.
Training weights only. This is a model, not a prediction of measured latency.
"""
from pathlib import Path
from collections import defaultdict,deque,Counter
import json
P=Path(__file__).resolve().parent;S=P.parent/'trace-attribution-20261109/graphs';G=[json.loads((S/f'four-long-task_graph_{r}.json').read_text()) for r in range(4)]
profile=json.loads((P/'training-profile.json').read_text());N=len(G[0]['all_tasks']);R=4;I=0x7ffffffffffffffe
prod=defaultdict(list);weights=[0]*(R*N)
for r,g in enumerate(G):
 for t,x in enumerate(g['all_tasks'][2:],2):prod[x['trigger_event']].append(r*N+t);weights[r*N+t]=profile['ranks'][r]['duration_ns'][t]
result={}
for policy in ['dependencies_only','fifo','static_critical']:
 edges=[[] for _ in range(R*N)];degree=[0]*(R*N)
 def add(a,b,kind):edges[a].append((b,kind));degree[b]+=1
 for r,g in enumerate(G):
  for t,x in enumerate(g['all_tasks'][2:],2):
   if x['dependent_event']==I:continue
   for a in prod[x['dependent_event']]:add(a,r*N+t,'remote_dependency' if a//N!=r else 'local_dependency')
 if policy!='dependencies_only':
  maps=[list(range(N)) for _ in range(R)] if policy=='fifo' else json.loads((P/'static_critical-plan.json').read_text())['maps']
  for r in range(R):
   for w in range(96):
    q=maps[r][2+w::96]
    for a,b in zip(q,q[1:]):add(r*N+a,r*N+b,'fifo_resource_order')
 queue=deque(r*N+t for r in range(R) for t in range(2,N) if degree[r*N+t]==0);distance=weights.copy();parent=[None]*(R*N);seen=0
 while queue:
  a=queue.popleft();seen+=1
  for b,kind in edges[a]:
   if distance[a]+weights[b]>distance[b]:distance[b]=distance[a]+weights[b];parent[b]=(a,kind)
   degree[b]-=1
   if degree[b]==0:queue.append(b)
 assert seen==R*(N-2)
 end=max((r*N+t for r in range(R) for t in range(2,N)),key=lambda x:distance[x]);length=distance[end];path=[];counts=Counter()
 while True:
  r,t=divmod(end,N);prev=parent[end]
  path.append({'rank':r,'task':t,'type':G[r]['all_tasks'][t]['task_type'],'weight_ns':weights[end],'incoming_edge':prev[1] if prev else None})
  if not prev:break
  counts[prev[1]]+=1;end=prev[0]
 result[policy]={'one_pass_chain_ms':length/1e6,'chain_task_count':len(path),'path_edge_counts':dict(counts),'path':list(reversed(path))}
 print(policy,length/1e6,dict(counts),flush=True)
result['interpretation']='Same prior FIFO training durations in every case, with zero send weights. Adding per-worker FIFO order can lengthen a dependency chain even when queues remain acyclic. One pass only; no prediction of uninstrumented latency or measured remote arrival time.'
(P/'queue-chain-model.json').write_text(json.dumps(result,indent=2)+'\n')

from pathlib import Path
from collections import defaultdict,deque
import importlib.util,json,time
P=Path(__file__).resolve().parent;OLD=P.parent/'static-priority-20261117';GR=P.parent/'trace-attribution-20261109/graphs'
s=importlib.util.spec_from_file_location('dispatch_order',P.parents[1]/'work/mirage/python/mirage/mpk/dispatch_order.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
G=[json.loads((GR/f'four-long-task_graph_{r}.json').read_text()) for r in range(4)];profile=json.loads((OLD/'training-profile.json').read_text());n=len(G[0]['all_tasks']);W=96
compact=[m.compact_graph(g,profile['ranks'][r]['duration_ns']) for r,g in enumerate(G)]
producers=defaultdict(list)
for r,g in enumerate(G):
 for t,x in enumerate(g['all_tasks'][2:],2):producers[x['trigger_event']].append(r*n+t)
weights=[v for r in profile['ranks'] for v in r['duration_ns']]
baseedges=[]
for r,g in enumerate(G):
 for t,x in enumerate(g['all_tasks'][2:],2):
  if x['dependent_event']!=m.INVALID:
   baseedges.extend((a,r*n+t) for a in producers[x['dependent_event']])
def evaluate(maps):
 edges=[[] for _ in weights];degree=[0]*len(weights)
 def add(a,b):edges[a].append(b);degree[b]+=1
 for a,b in baseedges:add(a,b)
 for r in range(4):
  for w in range(W):
   q=maps[r][2+w::W]
   for a,b in zip(q,q[1:]):add(r*n+a,r*n+b)
 queue=deque(r*n+t for r in range(4) for t in range(2,n) if degree[r*n+t]==0);distance=weights.copy();seen=0
 while queue:
  a=queue.popleft();seen+=1
  for b in edges[a]:
   distance[b]=max(distance[b],distance[a]+weights[b]);degree[b]-=1
   if degree[b]==0:queue.append(b)
 assert seen==4*(n-2),'queue constraints introduce a cycle'
 return max(distance)/1e6
result={}
for guard in ['fifo','none','subsequence','anchors']:
 if guard=='fifo':maps=[list(range(n)) for _ in range(4)];audit={}
 else:maps,audit=m.build_orders(compact,W,communication_guard=guard)
 bound=evaluate(maps);audit['queue_constrained_chain_ms']=bound
 if guard in ['subsequence','anchors']:
  for r,g in enumerate(G):
   for w in range(W):
    original=list(range(2+w,n,W));actual=maps[r][2+w::W]
    anchors={t for t in original if g['all_tasks'][t]['task_type'] in (107,301) or (g['all_tasks'][t]['dependent_event']!=m.INVALID and g['all_tasks'][t]['dependent_event']&0x1e00000000000000)}
    assert [t for t in original if t in anchors]==[t for t in actual if t in anchors]
    if guard=='anchors':assert all(original.index(t)==actual.index(t) for t in anchors)
  assert maps[0][2+16::W].index(114)<maps[0][2+16::W].index(306)
  audit['original_communication_order_validated']=True
  (P/f'{guard}-plan.json').write_text(json.dumps({'audit':audit,'maps':maps},separators=(',',':'))+'\n')
 result[guard]=audit;print(guard,json.dumps(audit),flush=True)
(P/'screening-results.json').write_text(json.dumps(result,indent=2)+'\n')

"""Read-only eligibility study for a future single-producer release store."""
from pathlib import Path
from collections import defaultdict
import json,sys
folder=Path(sys.argv[1]);out=Path(sys.argv[2]);rows=[]
INVALID=0x7ffffffffffffffe;TAG=0x1e00000000000000
for rank in range(4):
 g=json.loads((folder/f'task_graph_rank{rank}.json').read_text());tasks=g['all_tasks'];events=g['all_events']
 def local(event):
  if event==INVALID or event&TAG or ((event>>32)&0xffff)!=rank:return None
  return event&0xffffffff
 producers=defaultdict(list);writers={};aux={}
 for tid,t in enumerate(tasks[1:],1):
  e=local(t['trigger_event'])
  if e is not None:producers[e].append(tid)
  if t['task_type']==107:
   inp=t['inputs'][0];aux[tid]=local(writers[inp['base_ptr'],inp['offset']])
  if t['task_type']!=301:
   for obj in t['outputs'] or []:writers[obj['base_ptr'],obj['offset']]=t['trigger_event']
 reverse=[[] for _ in tasks]
 for tid,t in enumerate(tasks[1:],1):
  deps=[local(t['dependent_event'])]
  if tid in aux:deps.append(aux[tid])
  for e in deps:
   if e is not None:reverse[tid].extend(producers[e])
 roots=[tid for e,ids in producers.items() if events[e]['event_type']==910 for tid in ids]
 assert len(roots)==1
 seen=set();stack=list(roots)
 while stack:
  t=stack.pop()
  if t in seen:continue
  seen.add(t);stack.extend(reverse[t])
 candidates=[(e,ids[0]) for e,ids in producers.items() if events[e]['event_type']==900 and events[e]['num_triggers']==1 and len(ids)==1]
 bad=[dict(event=e,producer=t) for e,t in candidates if t not in seen]
 rows.append(dict(rank=rank,single_local_producer_events=len(candidates),producer_is_ancestor_of_local_end=sum(t in seen for e,t in candidates),not_proven=bad,all_candidates_proven=not bad))
out.write_text(json.dumps(dict(rows=rows,scope='Sufficient local declared-dependency paths plus the already enabled local-reduction guard. Remote dependencies are omitted, making the test conservative. This is not an implemented optimization or a latency prediction.'),indent=2)+'\n');print(json.dumps(rows,indent=2))

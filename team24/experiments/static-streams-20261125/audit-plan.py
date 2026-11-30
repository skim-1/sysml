"""Read-only safety/coverage audit for a future row-strided worker-stream policy."""
from pathlib import Path
from collections import defaultdict
import json,sys
source=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True);W=100;S=32
INVALID=0x7ffffffffffffffe;TAG=0x1e00000000000000
def key(e):return ((e>>32)&0xffff,e&0xffffffff,bool(e&TAG))
graphs=[json.loads((source/f'task_graph_rank{r}.json').read_text()) for r in range(4)];N=len(graphs[0]['all_tasks']);assert all(len(g['all_tasks'])==N for g in graphs)
producers=defaultdict(list);aux=[{} for _ in range(4)]
for rank,g in enumerate(graphs):
 writers={}
 for tid,t in enumerate(g['all_tasks'][1:],1):
  if t['task_type']==107:
   x=t['inputs'][0];aux[rank][tid]=writers[x['base_ptr'],x['offset']]
  if t['task_type']!=301:
   for x in t['outputs'] or []:writers[x['base_ptr'],x['offset']]=t['trigger_event']
  if t['trigger_event']!=INVALID:producers[key(t['trigger_event'])].append((rank,tid))
for k,v in producers.items():assert len(v)==graphs[k[0]]['all_events'][k[1]]['num_triggers']
parents={};non_topological=[]
for rank,g in enumerate(graphs):
 for tid,t in enumerate(g['all_tasks'][2:],2):
  deps=[t['dependent_event']]
  if tid in aux[rank]:deps.append(aux[rank][tid])
  pp=set()
  for e in deps:
   if e==INVALID:continue
   for r,p in producers[key(e)]:
    if p<2:continue
    pp.add((r,p))
    if (p,r)>=(tid,rank):non_topological.append((rank,tid,r,p))
  parents[rank,tid]=list(pp)
coverage=[]
for rank,g in enumerate(graphs):
 end=len(g['all_events'])-1;seeds=producers[rank,end,False];seen=set(seeds);stack=list(seeds)
 while stack:
  node=stack.pop()
  for p in parents.get(node,[]):
   if p not in seen:seen.add(p);stack.append(p)
 wanted={(r,t) for r in range(4) for t in range(2,N)};missing=wanted-seen
 coverage.append(dict(rank=rank,end_producers=seeds,ordinary_ancestors=len(seen&wanted),all_ordinary_world_tasks=4*(N-2),missing_count=len(missing),missing_examples=sorted(missing)[:12]))
q,rem=divmod(W,S);groups=[]
for sid in range(S):
 lo=(q+1)*sid if sid<rem else q*sid+rem;hi=lo+q+(sid<rem);groups.append((lo,hi))
expected=[[] for _ in range(W)];next_worker=[lo for lo,hi in groups]
for epoch in range(1,120):
 for sid,(lo,hi) in enumerate(groups):
  for base in range(2,N,W):
   for j in range(lo,hi):
    tid=base+j
    if tid>=N:continue
    worker=next_worker[sid];expected[worker].append((epoch,tid));next_worker[sid]=lo if worker==hi-1 else worker+1
for w in range(W):
 direct=[(e,t) for e in range(1,120) for t in range(2+w,N,W)]
 assert direct==expected[w],(w,'row-strided plan differs from stable-root FIFO replay')
result=dict(source=str(source),workers=W,logical_schedulers=S,tasks_per_rank=N,epoch_coverage=coverage,non_topological_edges=len(non_topological),non_topological_examples=non_topological[:10],stable_root_streams_match_row_stride_for_119_epochs=True,checked_ordinary_task_instances=119*(N-2),status='Read-only audit; no schedulerless implementation or GPU test yet.',limits=['Dependency ancestry and monotone task order do not independently prove tensor-buffer alias safety or floating-point correctness. Full numerical comparisons remain required.','Ordinary tasks match the existing stable-root FIFO mapping, not the current default rotating-root mapping. Batch preparation, root publication and shutdown require a separate protocol audit.','A proposed implementation would keep the original launch grid, with spare launch slots returning immediately, to preserve gridDim seen by unchanged tensor task code.'])
(out/'static-stream-plan-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

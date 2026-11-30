"""Read-only estimate of repeated successful local dependency checks."""
from pathlib import Path
from collections import Counter
import json,sys,numpy as np
source=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True);rows=[]
INVALID=0x7ffffffffffffffe;TAG=0x1e00000000000000
for rank in range(4):
 g=json.loads((source/'compiled'/f'task_graph_rank{rank}.json').read_text());events=np.array([t['dependent_event'] for t in g['all_tasks']],dtype=np.uint64)
 with np.load(source/f'task-timings-rank{rank}.npz') as z:own=z['owners'];timing=z['timing']
 hits=0;perfect_hits=0;local=0;poll=0;by_type=Counter();per_epoch=[];ids=np.arange(2,len(events))
 for epoch in range(len(own)):
  order=ids[np.lexsort((timing[0,epoch,2:],own[epoch,2:]))];last={};seen={};nhit=0
  for tid in order:
   e=int(events[tid])
   if e==INVALID or e&TAG or ((e>>32)&0xffff)!=rank:continue
   idx=e&0xffffffff
   if idx<=1 or idx>=len(g['all_events'])-1:continue
   local+=1;worker=int(own[epoch,tid])
   previous=seen.setdefault(worker,set())
   if e in previous:perfect_hits+=1
   previous.add(e)
   if last.get(worker)==e:
    hits+=1;nhit+=1;poll+=int(timing[3,epoch,tid]-timing[2,epoch,tid]);by_type[g['all_tasks'][tid]['task_type']]+=1
   last[worker]=e
  per_epoch.append(nhit)
 rows.append(dict(rank=rank,ordinary_local_wait_instances=local,one_entry_reuse_hits=hits,unlimited_per_worker_cache_hits=perfect_hits,hit_fraction=hits/local,recorded_poll_ms_per_worker_on_hits=poll/100/1e6,hits_per_epoch=per_epoch,hit_task_type_counts=dict(by_type)))
result=dict(source=str(source),rows=rows,status='Read-only audit; no check reuse implemented.',limits=['Same event and iteration only; remote/control events excluded. A one-entry cache remembers the last ordinary local event, even across intervening remote/no-dependency tasks.','A future implementation must preserve the first acquire and the existing CTA barrier. It must reset at kernel entry and reject other scheduling modes.','Recorded hit poll time includes profiler overhead; it is concurrent worker accounting, not promised recoverable wall time.'])
(out/'dependency-reuse-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(rows,indent=2))

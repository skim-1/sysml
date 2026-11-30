"""Read-only opportunity audit; no dependency check is removed by this script."""
from pathlib import Path
from collections import defaultdict
import json,sys,numpy as np
source=Path(sys.argv[1]);out=Path(sys.argv[2]);rows=[]
INVALID=0x7ffffffffffffffe;TAG=0x1e00000000000000
for rank in range(4):
 g=json.loads((source/'compiled'/f'task_graph_rank{rank}.json').read_text());N=len(g['all_tasks']);groups=defaultdict(list)
 for tid,t in enumerate(g['all_tasks'][1:],1):
  e=t['trigger_event']
  if e!=INVALID and not(e&TAG) and ((e>>32)&0xffff)==rank:groups[e&0xffffffff].append(tid)
 with np.load(source/f'task-timings-rank{rank}.npz') as z:own=z['owners'];timing=z['timing']
 eligible=0;same=0;always=0;poll_ns=0;examples=[]
 for tid,t in enumerate(g['all_tasks'][2:],2):
  e=t['dependent_event'];idx=e&0xffffffff
  if e==INVALID or e&TAG or ((e>>32)&0xffff)!=rank or idx<=1 or idx>=len(g['all_events'])-1:continue
  ids=groups.get(idx,[])
  if not ids or min(ids)<2 or len(ids)!=g['all_events'][idx]['num_triggers']:continue
  eligible+=len(own)
  mask=np.all(own[:,ids]==own[:,tid,None],axis=1)&np.all(timing[5][:,ids]<=timing[2,:,tid,None],axis=1)
  same+=int(mask.sum());always+=int(mask.all());poll_ns+=int((timing[3,:,tid]-timing[2,:,tid])[mask].sum())
  if mask.all() and len(examples)<5:examples.append(dict(consumer=tid,producers=ids,task_type=t['task_type']))
 rows.append(dict(rank=rank,local_ordinary_wait_instances=eligible,observed_same_worker_preceding_producer_instances=same,tasks_matching_in_all_passes=always,recorded_poll_ms_per_worker_for_these_instances=poll_ns/100/1e6,examples=examples))
result=dict(source=str(source),rows=rows,status='Read-only future-candidate audit; no elision implemented.',limits=['Observed same-worker order is not a general compile-time proof. Any future check elision needs a static all-epoch FIFO producer/consumer proof and CUDA memory-order analysis.','Recorded poll timers include instrumentation. Their sum is concurrent worker accounting, not promised recoverable wall time.','Remote events and control events are excluded. No GPU clock alignment is assumed.'])
(out/'same-worker-dependency-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(rows,indent=2))

"""Read-only FIFO graph audit; optimistic batching opportunity, not a speed estimate."""
from pathlib import Path
from collections import Counter
import json,sys,numpy as np
p=Path(sys.argv[1]);baseline=p.parent/'ring-index-20261124-32/profile-reference';rows=[]
for rank in range(4):
 g=json.loads((baseline/'compiled'/f'task_graph_rank{rank}.json').read_text());tasks=g['all_tasks'];events=g['all_events'];hist=Counter();atomic=0;runs=0;bytype=Counter()
 with np.load(baseline/f'task-timings-rank{rank}.npz') as saved:owners=saved['owners']
 for epoch,workers in enumerate(owners):
  for worker in range(100):
   prior=None;length=0
   for tid in np.flatnonzero(workers==worker):
    if tid<2:continue
    t=tasks[int(tid)];e=t['trigger_event'];index=e&0xffffffff
    shared=e!=0x7ffffffffffffffe and not(e&0x1e00000000000000) and ((e>>32)&0xffff)==rank and 1<index<len(events)-1 and events[index]['event_type']==900 and events[index]['num_triggers']>1
    key=e if shared else None
    if prior is not None and key!=prior:hist[length]+=1;runs+=1;length=0
    if shared:
     atomic+=1;length+=1;bytype[t['task_type']]+=1
    prior=key
   if prior is not None:hist[length]+=1;runs+=1
 rows.append(dict(rank=rank,passes=len(owners),shared_local_empty_completions=atomic,consecutive_same_counter_runs=runs,optimistic_updates_avoided=atomic-runs,run_length_histogram=dict(sorted(hist.items())),task_type_counts=dict(bytype)))
result=dict(baseline=str(baseline),ranks=rows,limits=['Only consecutive same-local-counter completions in each fixed FIFO worker are grouped.','Assumes one publication per entire run; finite batch limits or flush rules would reduce savings.','Counts do not measure counter contention, critical-path benefit, implementation overhead or a speedup.','No batching implementation or GPU execution was performed by this audit.'])
(p/'shared-counter-runs-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

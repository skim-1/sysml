"""Read-only audit: could one worker publish several local completions together?
No implementation or performance claim. Reconstructing worker ownership uses the
already-validated deterministic FIFO replay and retained assigned-profiler data.
"""
from pathlib import Path
from collections import Counter,defaultdict
import json,sys,numpy as np
source=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True);reports=[]
for rank in range(4):
 graph=json.loads((source/'compiled'/f'task_graph_rank{rank}.json').read_text());N=len(graph['all_tasks']);events=np.array([t['trigger_event'] for t in graph['all_tasks'][2:]],np.uint64)
 ids=(events&0xffffffff).astype(np.int64)
 valid=(events!=0x7ffffffffffffffe)&((events&0x1e00000000000000)==0)&(((events>>32)&0xffff)==rank)&(ids>1)&(ids<len(graph['all_events'])-1)
 tids=np.arange(2,N)[valid];eid=ids[valid]
 with np.load(source/f'task-timings-rank{rank}.npz') as z:owners=z['owners'].copy();E=z['passes'].item()
 all_weights=[];epoch_rows=[]
 for epoch in range(E):
  groups=defaultdict(list)
  for tid,event,worker in zip(tids,eid,owners[epoch,tids]):groups[int(event),int(worker)].append(int(tid))
  weights={int(tid):0 for tid in tids}
  for (event,worker),producers in groups.items():weights[max(producers)]=len(producers)
  # The weighted sum for each event must equal its original producer count.
  totals=Counter()
  for tid,event in zip(tids,eid):totals[int(event)]+=weights[int(tid)]
  for event,count in totals.items():assert count==graph['all_events'][event]['num_triggers'],(rank,event,count)
  all_weights.append(weights);hist=Counter(len(v) for v in groups.values())
  epoch_rows.append(dict(epoch=epoch+1,eligible_local_completions=len(tids),group_publications=len(groups),potential_avoided_atomic_updates=len(tids)-len(groups),maximum_weight=max(hist),groups_by_weight=dict(hist)))
 stable=all(w==all_weights[0] for w in all_weights)
 base=defaultdict(list)
 for tid,event in zip(tids,eid):base[int(event),(int(tid)-2)%100].append(int(tid))
 direct_weights={int(tid):0 for tid in tids}
 for group in base.values():direct_weights[max(group)]=len(group)
 assert stable and direct_weights==all_weights[0],(rank,'weights vary under actual FIFO rotor permutations')
 changed=[dict(task_id=tid,weight=weight,event=int(ids[tid-2])) for tid,weight in all_weights[0].items() if weight!=1]
 reports.append(dict(rank=rank,epochs=E,weights_identical_across_observed_fifo_rotations=stable,weights_match_static_row_slot_partition=True,epoch_rows=epoch_rows,changed_examples=changed[:20]))
 print(rank,epoch_rows[0], 'static_weights',stable,flush=True)
(out/'producer-group-audit.json').write_text(json.dumps(dict(source=str(source),reports=reports,limits=['Grouping opportunity only,not an implemented or timed scheduler.','Deferring local release requires a memory-order/liveness proof;remoteNVSHMEM signaling is not covered.','All dependency polls must use full event thresholds;partial-progress consumers would invalidate grouping.','A descriptor weight table or packed field has its own overhead.','Observed17epoch rotor invariance is supporting evidence;general validity needs a compiler partition proof or runtime guard.']),indent=2)+'\n')

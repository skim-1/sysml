"""Observed local signal-start to consumer poll-end intervals, not readiness latency.
Only consumers already polling in BOTH captures are matched. Absolute rank
clocks are never compared. Store visibility is not inferred from signal end.
"""
from pathlib import Path
from collections import defaultdict
import json,sys,numpy as np
p=Path(sys.argv[1]);INVALID=0x7ffffffffffffffe;TAG=0x1e00000000000000;reports=[]
for rank in range(4):
 g=json.loads((p/'profile-reference/compiled'/f'task_graph_rank{rank}.json').read_text());tasks=g['all_tasks'];N=len(tasks);producers=defaultdict(list)
 for tid,t in enumerate(tasks[2:],2):
  e=t['trigger_event']
  if e!=INVALID and not(e&TAG) and (e>>32)&0xffff==rank:producers[e&0xffffffff].append(tid)
 timing=[]
 for arm in ['reference','candidate']:
  with np.load(p/f'profile-{arm}'/f'task-timings-rank{rank}.npz') as a:timing.append(a['timing'])
 eligible=np.zeros(N,dtype=bool);local=np.zeros(N,dtype=bool);latest=[]
 for t in timing:
  ready_starts={event:np.max(t[4,:,ids],axis=0) for event,ids in producers.items()}
  # Advanced indexing above produces [producer, pass].
  assert all(len(v)==17 for v in ready_starts.values())
  last=np.zeros((17,N),dtype=np.int64)
  for tid,task in enumerate(tasks[2:],2):
   e=task['dependent_event']
   if e==INVALID or e&TAG or (e>>32)&0xffff!=rank:continue
   index=e&0xffffffff
   if index not in ready_starts:continue
   # Reductions also have a separate local guard; their declared remote input
   # was excluded above. Reject any remaining reduction to keep one-input scope.
   if task['task_type']==107:continue
   assert len(producers[index])==g['all_events'][index]['num_triggers']
   local[tid]=True;eligible[tid]=1<index<len(g['all_events'])-1 and g['all_events'][index]['num_triggers']==1
   last[:,tid]=ready_starts[index]
  latest.append(last)
 masks=[local[None,:] & (t[2]<=last) & (last<=t[3]) for t,last in zip(timing,latest)]
 matched=masks[0]&masks[1]
 for name,group in [('eligible_single_producer',eligible),('other_local_dependencies',local&~eligible)]:
  choose=matched&group[None,:];values=[(t[3]-last)[choose]/1000 for t,last in zip(timing,latest)]
  assert len(values[0])==len(values[1])
  reports.append(dict(rank=rank,group=name,matched_consumer_intervals=len(values[0]),reference_us_p50_p95_p99_max=np.percentile(values[0],[50,95,99,100]).tolist() if len(values[0]) else None,candidate_us_p50_p95_p99_max=np.percentile(values[1],[50,95,99,100]).tolist() if len(values[1]) else None,reference_mean_us=float(np.mean(values[0])) if len(values[0]) else None,candidate_mean_us=float(np.mean(values[1])) if len(values[1]) else None))
result=dict(ranks=reports,definition='Latest required producer signaling-start to consumer poll-end, matched same task/pass consumers already polling at that start in both separate captures.',limits=['Includes signaling issue/visibility, polling detection, timer/runtime overhead; not pure scheduler or detection latency.','No store-end timestamp is used as a visibility bound.','Necessary producer computation before signaling is excluded; this is not an idle-time breakdown.','One instrumented capture per arm; these events are not independent process trials and provide no speedup confidence interval.','Conditional matched subset; omitted remote/control/reduction dependencies can matter elsewhere.'])
(p/'local-handoff-intervals.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

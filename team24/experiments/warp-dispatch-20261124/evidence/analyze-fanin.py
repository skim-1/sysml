"""Read-only profiling diagnostic; phase times do not isolate atomic contention."""
from pathlib import Path
import json,sys,collections,numpy as np
folder=Path(sys.argv[1]);out=Path(sys.argv[2]);buckets=collections.defaultdict(list);events=[]
INVALID=0x7ffffffffffffffe;TAG=0x1e00000000000000
for rank in range(4):
 g=json.loads((folder/'compiled'/f'task_graph_rank{rank}.json').read_text())
 with np.load(folder/f'task-timings-rank{rank}.npz') as z:timing=z['timing']
 grouped=collections.defaultdict(list)
 for tid,t in enumerate(g['all_tasks'][2:],2):
  ev=t['trigger_event']
  if ev==INVALID:bucket='no_completion_event'
  elif ev&TAG:bucket='remote_signal_path'
  else:
   er=(ev>>32)&0xffff;ei=ev&0xffffffff
   assert er==rank and ei<len(g['all_events'])
   desc=g['all_events'][ei];k=desc['num_triggers']
   bucket='local_control' if desc['event_type']!=900 else 'local_fanin_1' if k==1 else 'local_fanin_2_7' if k<8 else 'local_fanin_8_31' if k<32 else 'local_fanin_32_plus'
   if desc['event_type']==900:grouped[ei].append(tid)
  durations=(timing[5,:,tid]-timing[4,:,tid])/1000
  assert np.all(durations>=0)
  buckets[bucket].append(durations)
 for ei,ids in grouped.items():
  k=g['all_events'][ei]['num_triggers']
  if k<8:continue
  durations=(timing[5][:,ids]-timing[4][:,ids])/1000
  finish=timing[1][:,ids]
  events.append(dict(rank=rank,event_index=ei,declared_fanin=k,local_producer_tasks=len(ids),passes=timing.shape[1],
       aggregate_signaling_ms=float(durations.sum()/1000),median_signaling_us=float(np.median(durations)),
       p95_signaling_us=float(np.quantile(durations,.95)),median_producer_finish_spread_us=float(np.median((finish.max(axis=1)-finish.min(axis=1))/1000))))
summary=[]
for bucket,arrays in buckets.items():
 a=np.concatenate(arrays);summary.append(dict(bucket=bucket,task_instances=len(a),recorded_ms_per_worker=float(a.sum()/1000/400),median_us=float(np.median(a)),p95_us=float(np.quantile(a,.95))))
result=dict(source_folder=str(folder),buckets=summary,largest_local_events=sorted(events,key=lambda r:r['aggregate_signaling_ms'],reverse=True)[:40],limits=['Completion phase includes bookkeeping, counter access and profiler work; these are not measured atomic-only costs.','Fan-in or overlapping phase ranges alone do not prove contention or a possible latency saving.','Aggregate phase time divided by 400 workers is accounting, not serial wall time.'])
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary,indent=2))

"""Test same-queue head blocking, beyond global ready/blocked coexistence."""
import csv,json,bisect
from pathlib import Path
p=Path(__file__).resolve().parent
m=list(csv.DictReader((p/'mapped-compute-tasks.csv').open()));r=list(csv.DictReader((p/'task-readiness.csv').open()))
for a in [m,r]:
 for x in a:
  for k in x:x[k]=int(x[k])
ready={(x['iteration'],x['task_id']):x for x in r};blocked={i:[]for i in range(96)}
for x in m:
 rr=ready.get((x['iteration'],x['task_id']))
 if rr and x['wait_start']<min(x['wait_end'],rr['ready_lower_ns']):
  blocked[x['block_id']].append((x['wait_start'],min(x['wait_end'],rr['ready_lower_ns']),x['iteration'],x['task_id']))
for a in blocked.values():a.sort()
intervals=[];examples=[]
for x in r:
 a=x['ready_upper_ns'];b=x['compute_start_ns'];w=x['worker']
 if a>=b:continue
 for st,en,it,task in blocked[w]:
  if st>=b:break
  if en<=a:continue
  lo=max(st,a);hi=min(en,b)
  if lo<hi:
   assert (it,task)!=(x['iteration'],x['task_id'])
   intervals.append((lo,hi));examples.append({'worker':w,'blocked_head':(it,task),'ready_later_task':(x['iteration'],x['task_id']),'overlap_ns':hi-lo})
merged=[]
for a,b in sorted(intervals):
 if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
 else:merged.append([a,b])
out={'method':'Intersect definitely-blocked assigned-task wait intervals with guaranteed-ready unstarted tasks assigned to the SAME worker. Excludes ambiguous readiness boundaries.','candidate_intersections':len(examples),'union_wall_time_ns':sum(b-a for a,b in merged),'examples':sorted(examples,key=lambda x:x['overlap_ns'],reverse=True)[:20],'limitation':'Zero confirmed intersections does not exclude head blocking within uncertain release intervals. A queue reorder is a hypothesis until a policy run validates it.'}
(p/'queue-head-analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

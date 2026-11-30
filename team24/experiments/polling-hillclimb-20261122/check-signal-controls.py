"""Actual task-graph counter/control equivalence; CPU only, not memory ordering."""
from pathlib import Path
from collections import Counter
import json,tarfile
p=Path(__file__).resolve().parent
with tarfile.open(p.parent/'dynamic-stage-capture-20261117/task-graphs-w100.tar.gz') as f:graphs=[json.load(f.extractfile(f'task_graph_rank{r}.json')) for r in range(4)]
for g in graphs:
 assert [g['all_events'][i]['event_type'] for i in [0,1,-1]]==[911,903,910]
 assert set(e['event_type'] for e in g['all_events'][2:-1])=={900}
counts=Counter();old=[];fast=[];updates=0
for epoch in range(1,18):
 for tid in range(1,len(graphs[0]['all_tasks'])):
  for rank,g in enumerate(graphs):
   event=g['all_tasks'][tid]['trigger_event'];owner=(event>>32)&0xffff;idx=event&0xffffffff
   counts[event]+=1;updates+=1;desc=graphs[owner]['all_events'][idx]
   if counts[event]==desc['num_triggers']*epoch and desc['event_type']!=900:old.append([epoch,owner,idx])
   if idx in (1,len(graphs[owner]['all_events'])-1) and counts[event]==desc['num_triggers']*epoch:fast.append([epoch,owner,idx])
assert old==fast and len(old)==17*4*2
out={'cpu_only':True,'counter_updates':updates,'matched_control_events':len(old),'passes':17,'ranks':4,'all_other_events_empty':True,'control_sequences_equal':True}
(p/'signal-control-check.json').write_text(json.dumps(out,indent=2)+'\n');print(out)

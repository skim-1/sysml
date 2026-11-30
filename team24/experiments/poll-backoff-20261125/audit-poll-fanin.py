"""Stratify existing poll ranges by declared dependency fan-in; no cause assumed."""
from pathlib import Path
from collections import defaultdict
import json,sys,numpy as np
p=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True);rows=[];INVALID=0x7ffffffffffffffe;TAG=0x1e00000000000000
for rank in range(4):
 g=json.loads((p/'compiled'/f'task_graph_rank{rank}.json').read_text())
 with np.load(p/f'task-timings-rank{rank}.npz') as z:t=z['timing'];E=t.shape[1]
 groups=defaultdict(lambda:dict(instances=0,poll_ns=0))
 for tid,task in enumerate(g['all_tasks'][2:],2):
  e=task['dependent_event'];idx=e&0xffffffff
  if e==INVALID:key='no_declared_dependency'
  elif e&TAG:key='remote_dependency_including_local_guard'
  elif idx<=1 or idx>=len(g['all_events'])-1:key='local_control'
  else:
   n=g['all_events'][idx]['num_triggers'];key='local_1' if n==1 else 'local_2_4' if n<=4 else 'local_5_16' if n<=16 else 'local_17_64' if n<=64 else 'local_65_plus'
  groups[key]['instances']+=E;groups[key]['poll_ns']+=int((t[3,:,tid]-t[2,:,tid]).sum())
 rows.append(dict(rank=rank,categories={k:dict(instances=v['instances'],recorded_poll_ms_per_worker=v['poll_ns']/100/1e6) for k,v in groups.items()}))
(out/'poll-fanin-audit.json').write_text(json.dumps(dict(source=str(p),rows=rows,limits=['Recorded polling ranges include instrumentation and necessary dependency waits. Fan-in alone does not establish counter contention, avoidable waiting or recoverable wall time.','Remote category can include the separate local-reduction guard inside the parent poll range.']),indent=2)+'\n');print(json.dumps(rows,indent=2))

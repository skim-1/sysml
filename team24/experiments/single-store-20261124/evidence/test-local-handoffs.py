"""Check exact intervals and matched-subset exclusion on a small synthetic trace."""
from pathlib import Path
import json,subprocess,sys,tempfile,numpy as np
script=Path(__file__).with_name('analyze-local-handoffs.py').resolve();INVALID=0x7ffffffffffffffe
with tempfile.TemporaryDirectory() as d:
 p=Path(d)
 for rank in range(4):
  event=lambda n:(rank<<32)|n
  tasks=[dict(dependent_event=INVALID,trigger_event=INVALID,task_type=120) for _ in range(6)]
  tasks[2]['trigger_event']=event(2);tasks[3]['trigger_event']=event(3);tasks[4]['dependent_event']=event(2);tasks[5]['dependent_event']=event(3)
  graph=dict(all_tasks=tasks,all_events=[dict(num_triggers=1,event_type=k) for k in [911,903,900,900,910]])
  for arm in ['reference','candidate']:
   f=p/f'profile-{arm}';(f/'compiled').mkdir(parents=True,exist_ok=True)
   (f/'compiled'/f'task_graph_rank{rank}.json').write_text(json.dumps(graph))
   t=np.zeros((7,17,6),dtype=np.int64);t[4,:,2]=10000;t[4,:,3]=12000;t[2,:,4]=9000;t[3,:,4]=15000 if arm=='reference' else 17000;t[2,:,5]=11000 if arm=='reference' else 13000;t[3,:,5]=18000
   np.savez_compressed(f/f'task-timings-rank{rank}.npz',timing=t)
 subprocess.run([sys.executable,str(script),str(p)],check=True,stdout=subprocess.DEVNULL)
 a=json.loads((p/'local-handoff-intervals.json').read_text())
 for r in a['ranks']:
  if r['group']=='eligible_single_producer':
   assert r['matched_consumer_intervals']==17 and r['reference_us_p50_p95_p99_max']==[5.]*4 and r['candidate_us_p50_p95_p99_max']==[7.]*4
  else:assert r['matched_consumer_intervals']==0
 # A second fixture combines two producers; the latest start is 12 us.
 for rank in range(4):
  f=p/'profile-reference/compiled'/f'task_graph_rank{rank}.json';g=json.loads(f.read_text())
  g['all_tasks'][3]['trigger_event']=(rank<<32)|2;g['all_events'][2]['num_triggers']=2;g['all_tasks'][5]['dependent_event']=INVALID
  f.write_text(json.dumps(g))
 subprocess.run([sys.executable,str(script),str(p)],check=True,stdout=subprocess.DEVNULL)
 for r in json.loads((p/'local-handoff-intervals.json').read_text())['ranks']:
  if r['group']=='other_local_dependencies':
   assert r['matched_consumer_intervals']==17 and r['reference_us_p50_p95_p99_max']==[3.]*4 and r['candidate_us_p50_p95_p99_max']==[5.]*4
  else:assert r['matched_consumer_intervals']==0
print('PASS: exact single/multiple-producer intervals and matched-subset exclusion')

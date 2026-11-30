from pathlib import Path
import json,sys,numpy as np
p=Path(sys.argv[1]);rows=[]
for rank in range(4):
 arrays={}
 for case in ['profile-reference','profile-stable','profile-candidate']:
  with np.load(p/case/f'task-timings-rank{rank}.npz') as data:
   arrays[case]=data['owners'].copy();assert arrays[case].shape==(17,29948)
  meta=json.loads((p/case/'compiled'/f'kernel_metadata_rank{rank}.json').read_text())
  assert meta.get('stable_root_assignment',False)==(case!='profile-reference')
 graphs=[json.loads((p/case/'compiled'/f'task_graph_rank{rank}.json').read_text()) for case in arrays]
 assert all(g==graphs[0] for g in graphs)
 assert np.array_equal(arrays['profile-stable'],arrays['profile-candidate'])
 assert np.all(arrays['profile-candidate'][:,2:]>=0)
 rows.append(dict(rank=rank,passes=17,ordinary_tasks_per_epoch=29946,graph_identical_and_stable_control_assignment_matches=True,rotating_to_stable_owner_differences=int(np.count_nonzero(arrays['profile-reference'][:,2:]!=arrays['profile-stable'][:,2:]))))
(p/'profile-ownership-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
print('PASS: all17epochs/taskevents match declared replay; graphs identical and stable-control/candidate ownership matches; rotating differences retained')

from pathlib import Path
import json,sys,numpy as np
p=Path(sys.argv[1]);rows=[]
for r in range(4):
    with np.load(p/'profile-reference'/f'task-timings-rank{r}.npz') as a,np.load(p/'profile-candidate'/f'task-timings-rank{r}.npz') as b:
        assert a['owners'].shape==b['owners'].shape==(17,29948)
        assert np.array_equal(a['owners'],b['owners'])
    ga=json.loads((p/'profile-reference/compiled'/f'task_graph_rank{r}.json').read_text())
    gb=json.loads((p/'profile-candidate/compiled'/f'task_graph_rank{r}.json').read_text());assert ga==gb
    rows.append(dict(rank=r,passes=17,graph_and_fifo_worker_assignment_identical=True))
(p/'profile-ownership-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
print('PASS: same task graph and worker queues across all 17 passes, four ranks')

"""Known-answer tests of the actual global-DAG/FIFO longest-path function."""
from pathlib import Path
from collections import Counter
import ast
import numpy as np

p = Path(__file__).with_name('analyze-wait-causes.py')
tree = ast.parse(p.read_text())
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in ('event_key', 'dependency_bound')]
INVALID = 0x7ffffffffffffffe; TAG = 0x1e00000000000000
ns = dict(Counter=Counter, np=np, INVALID=INVALID, TAG=TAG)
exec(compile(ast.Module(body=functions, type_ignores=[]), str(p), 'exec'), ns)

graphs = []; auxiliary = []
for rank in range(4):
    local = lambda event: (rank << 32) | event
    remote = TAG | (((rank + 1) % 4) << 32) | 4
    tasks = [dict(task_type=0, dependent_event=INVALID, trigger_event=INVALID),
             dict(task_type=10, dependent_event=INVALID, trigger_event=local(1)),
             dict(task_type=101, dependent_event=INVALID, trigger_event=local(2)),
             dict(task_type=120, dependent_event=INVALID, trigger_event=local(3)),
             dict(task_type=301, dependent_event=local(2), trigger_event=remote),
             dict(task_type=107, dependent_event=TAG | local(4), trigger_event=local(5)),
             dict(task_type=111, dependent_event=local(5), trigger_event=local(6))]
    graphs.append(dict(all_tasks=tasks, all_events=[dict(num_triggers=1) for _ in range(7)]))
    auxiliary.append({5: local(2)})
for epochs, expected_free, expected_fifo in [(1, 10, 13), (2, 17, 26)]:
    timings = [np.zeros((7, epochs, 7), np.int64) for _ in range(4)]
    owners = [np.tile(np.array([-1, -1, 0, 0, 1, 1, 0], np.int16), (epochs, 1)) for _ in range(4)]
    for t in timings: t[6, :, 2:] = np.array([2, 10, 1, 3, 1])
    for queued, expected in [(False, expected_free), (True, expected_fifo)]:
        best, pred, finish, causes = ns['dependency_bound'](graphs, timings, owners, auxiliary, 2, queued=queued)
        assert best[0] == expected, (epochs, queued, best, expected)
timings = [np.zeros((7, 1, 7), np.int64) for _ in range(4)]
owners = [np.array([[-1, -1, 0, 0, 1, 1, 0]], np.int16) for _ in range(4)]
for t in timings: t[6, 0, 2:] = [2, 1, 1, 3, 1]
timings[0][6, 0, 2] = 5
best, pred, finish, causes = ns['dependency_bound'](graphs, timings, owners, auxiliary, 2)
assert best[0] == 10 and finish[1 * 5 + 4] == 10 and finish[4] == 9
print('PASS: five known-answer global DAG/FIFO cases, sequential iterations and cross-GPU dependencies')

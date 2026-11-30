"""Compare queue assignments under identical measured task durations."""
from pathlib import Path
from collections import Counter
import ast
import json
import sys
import numpy as np

root = Path(sys.argv[1]); source = Path(__file__).with_name('analyze-wait-causes.py')
tree = ast.parse(source.read_text())
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in ('event_key', 'dependency_bound')]
ns = dict(Counter=Counter, np=np, INVALID=0x7ffffffffffffffe, TAG=0x1e00000000000000)
exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), ns)
data = {}
for case in ['profile-reference', 'profile-fast']:
    folder = root / case
    metadata = json.loads((folder / 'compiled/kernel_metadata_rank0.json').read_text())
    graphs = [json.loads((folder / 'compiled' / f'task_graph_rank{r}.json').read_text()) for r in range(4)]
    timings = []; owners = []; auxiliary = []
    for rank, graph in enumerate(graphs):
        with np.load(folder / f'task-timings-rank{rank}.npz', allow_pickle=False) as saved:
            timings.append(saved['timing']); owners.append(saved['owners'])
        writers = {}; aux = {}
        for tid, task in enumerate(graph['all_tasks'][1:], 1):
            if task['task_type'] == 107:
                local = task['inputs'][0]; aux[tid] = writers[local['base_ptr'], local['offset']]
            if task['task_type'] != 301:
                for out in task['outputs'] or []:
                    writers[out['base_ptr'], out['offset']] = task['trigger_event']
        auxiliary.append(aux)
    data[case] = (metadata, graphs, timings, owners, auxiliary)
assert data['profile-reference'][1] == data['profile-fast'][1]
rows = []
for weight_case, (metadata, graphs, timings, _, auxiliary) in data.items():
    row = dict(duration_source=weight_case, task_graphs_identical=True, assignments={})
    for assignment_case, (meta, _, _, owners, _) in data.items():
        best, _, _, _ = ns['dependency_bound'](graphs, timings, owners, auxiliary,
                                              meta['num_workers'], queued=True)
        row['assignments'][assignment_case] = dict(workers=meta['num_workers'],
            schedulers=meta['num_local_schedulers'] // 4, fixed_queue_bound_ms=best[0] / 1e6)
    row['bound_reduction_with_candidate_assignment_ms'] = (
        row['assignments']['profile-reference']['fixed_queue_bound_ms']
        - row['assignments']['profile-fast']['fixed_queue_bound_ms'])
    rows.append(row); print(json.dumps(row), flush=True)
result = dict(comparisons=rows, limit='Identical measured task durations held fixed within each row. These are queue-specific lower bounds with zero unmeasured transport/signaling cost, not predictions of achieved latency or speedup.')
(root / 'fixed-duration-queue-comparison.json').write_text(json.dumps(result, indent=2) + '\n')

"""Require exactly the same tensor-task DAG while changing worker ownership."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys

root = Path(sys.argv[1])
baseline = root / 'compile-reference/compiled'
references = [json.loads((baseline / f'task_graph_rank{r}.json').read_text()) for r in range(4)]
rows = []
for folder in sorted(root.iterdir()):
    if not folder.is_dir() or not (folder / 'output.json').exists():
        continue
    output = json.loads((folder / 'output.json').read_text())
    for rank in range(4):
        graph = json.loads((folder / 'compiled' / f'task_graph_rank{rank}.json').read_text())
        meta = json.loads((folder / 'compiled' / f'kernel_metadata_rank{rank}.json').read_text())
        assert graph == references[rank], (folder.name, rank, 'Task graph changed')
        assert meta['num_workers'] == output['num_workers']
        assert meta.get('lm_head_partitions', meta['num_workers']) == 100
        assert output['lm_head_partitions'] == 100
        encoded = json.dumps(graph, sort_keys=True, separators=(',', ':')).encode()
        rows.append(dict(case=folder.name, rank=rank, workers=meta['num_workers'],
                         head_partitions=100, exactly_matches_reference_graph=True,
                         graph_sha256=hashlib.sha256(encoded).hexdigest(),
                         tasks=len(graph['all_tasks']), events=len(graph['all_events']),
                         task_type_counts=dict(Counter(t['task_type'] for t in graph['all_tasks']))))
(root / 'identical-task-graphs.json').write_text(json.dumps(rows, indent=2) + '\n')
print('EXACT_GRAPH_MATCHES', len(rows), 'rank/configurations; task descriptors and dependency events unchanged')

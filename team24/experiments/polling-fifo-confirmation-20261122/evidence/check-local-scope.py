"""Check same-GPU producer ownership for all non-NVSHMEM dependency events.

Graph validation supports the scope hypothesis; it is not a memory-model proof.
Host initialization precedes launch; the experimental mode is one offline request.
"""
from pathlib import Path
from collections import Counter
import json
import sys

compiled = Path(sys.argv[1])
rows = []
INVALID = 0x7ffffffffffffffe
TAG = 0x1e00000000000000
for rank in range(4):
    graph = json.loads((compiled / f'task_graph_rank{rank}.json').read_text())
    tasks = graph['all_tasks']
    counts = Counter(t['trigger_event'] for t in tasks[1:]
                     if t['trigger_event'] != INVALID and not (t['trigger_event'] & TAG))
    local = remote = 0
    dependencies = set()
    for task in tasks[1:]:
        event = task['dependent_event']
        if event == INVALID:
            continue
        if event & TAG:
            remote += 1
            continue
        local += 1
        dependencies.add(event)
        assert ((event >> 32) & 0xffff) == rank
        assert event in counts, (rank, event)
        assert counts[event] == graph['all_events'][event & 0xffffffff]['num_triggers']
    rows.append(dict(rank=rank, local_dependent_tasks=local,
                     unique_local_dependencies=len(dependencies),
                     unchanged_nvshmem_dependent_tasks=remote,
                     every_local_dependency_has_expected_same_gpu_producers=True))
print(json.dumps(dict(cpu_only=True, graphs=str(compiled), ranks=rows,
                     limit='Checks graph ownership/counts, not GPU memory ordering or all possible model graphs.'), indent=2))

"""Compare timed task types; descriptive instrumented samples, not causal costs."""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import json
import sys
import numpy as np

root = Path(sys.argv[1]); rows = []
for name in ['profile-reference', 'profile-fast']:
    folder = root / name
    for rank in range(4):
        durations = defaultdict(list)
        graph = json.loads((folder / 'compiled' / f'task_graph_rank{rank}.json').read_text())
        expected = Counter(t['task_type'] for t in graph['all_tasks'][2:])
        with (folder / f'assigned.rank{rank}.trial-00.csv').open() as f:
            reader = csv.reader(f); ix = {key: i for i, key in enumerate(next(reader))}
            for row in reader:
                if row[ix['actor']] != 'worker': continue
                code = int(row[ix['event_no']])
                if not (8 <= code <= 28 or code == 31): continue
                if int(row[ix['event_type']]) != 0: continue
                a, b = int(row[ix['start_ns']]), int(row[ix['end_ns']])
                assert b >= a
                durations[301 if code == 31 else code + 93].append(b - a)
        assert set(durations) == set(expected)
        assert all(len(values) == 17 * expected[kind] for kind, values in durations.items())
        for kind, values in sorted(durations.items()):
            a = np.asarray(values)
            rows.append(dict(case=name, rank=rank, task_type=kind, timed_tasks=len(values),
                             aggregate_task_ms=int(a.sum()) / 1e6,
                             task_duration_us_p50_p95_p99=[float(x) for x in np.quantile(a/1000, [.5, .95, .99])]))
        print('TASK_DURATION_TYPES_CHECKED', name, rank, sum(map(len, durations.values())), flush=True)
comparison = []
for kind in sorted({r['task_type'] for r in rows}):
    rr = [r for r in rows if r['case'] == 'profile-reference' and r['task_type'] == kind]
    cc = [r for r in rows if r['case'] == 'profile-fast' and r['task_type'] == kind]
    ref = sum(r['aggregate_task_ms'] for r in rr) / 4
    fast = sum(r['aggregate_task_ms'] for r in cc) / 4
    assert len(rr) == len(cc) == 4
    assert all(a['timed_tasks'] == b['timed_tasks'] for a, b in zip(rr, cc))
    comparison.append(dict(task_type=kind, mean_rank_reference_aggregate_task_ms=ref,
                           mean_rank_candidate_aggregate_task_ms=fast,
                           difference_aggregate_task_ms=fast-ref,
                           candidate_percent_change=100*(fast/ref-1)))
(root / 'task-duration-comparison.json').write_text(json.dumps(dict(per_rank=rows, comparison=comparison,
    limit='One instrumented invocation per arm. Same task counts; different worker ownership and execution order. Timing includes profiler effects and resource interference. Summed task time is not wall time, pure arithmetic cost or a causal breakdown.'), indent=2)+'\n')
print(json.dumps(comparison, indent=2))

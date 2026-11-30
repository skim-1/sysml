"""Compare the same first-borrowed send tasks with FIFO, on rank-local clocks."""
from pathlib import Path
from collections import defaultdict
import csv
import json
import sys
import numpy as np

root = Path(sys.argv[1]); rows = []
fast = root / 'profile-fast'; ref = root / 'profile-reference'
meta = json.loads((fast / 'compiled/kernel_metadata_rank0.json').read_text())
W, L = meta['num_workers'], meta['lending_blocks']
membership = {}
for name in ['global', 'fifo']:
    with (fast / f'{name}-chain-tasks.csv').open() as f:
        membership[name] = {(int(r['epoch']), int(r['rank']), int(r['task_id'])) for r in csv.DictReader(f)}
quantiles = lambda a: [float(x) for x in np.quantile(a, [.5, .95, 1])]
for rank in range(4):
    graph = json.loads((fast / 'compiled' / f'task_graph_rank{rank}.json').read_text())
    assert graph == json.loads((ref / 'compiled' / f'task_graph_rank{rank}.json').read_text())
    with np.load(fast / f'task-timings-rank{rank}.npz') as saved:
        t, owners = saved['timing'], saved['owners']
    with np.load(ref / f'task-timings-rank{rank}.npz') as saved: baseline = saved['timing']
    assert t.shape[1] == baseline.shape[1] == 17
    producers = defaultdict(list)
    for i, task in enumerate(graph['all_tasks']): producers[task['trigger_event']].append(i)
    for epoch in range(17):
        first = int(t[0, epoch, 2:].min())
        for worker in range(W-L, W):
            ids = np.flatnonzero(owners[epoch] == worker)
            tid = int(ids[np.argmin(t[0, epoch, ids])]); task = graph['all_tasks'][tid]
            assert tid == min(ids), 'First task violates captured FIFO order'
            assert task['task_type'] == 301
            dep = task['dependent_event']; group = producers[dep]
            assert dep != 0x7ffffffffffffffe and not(dep & 0x1e00000000000000)
            assert group and all(i >= 2 for i in group)
            ready = int(t[5, epoch, group].max())
            base_ready = int(baseline[5, epoch, group].max())
            assert int(t[2, epoch, tid]) >= ready
            rows.append(dict(rank=rank, epoch=epoch+1, worker=worker, task_id=tid,
                             task_type=301, local_producer_ids=group,
                             candidate_ready_to_poll_us=(int(t[2, epoch, tid])-ready)/1000,
                             fifo_same_task_ready_to_poll_us=max(0, int(baseline[2, epoch, tid])-base_ready)/1000,
                             fifo_same_task_poll_started_before_confirmed_ready=int(baseline[2, epoch, tid])<base_ready,
                             candidate_ready_to_compute_us=(int(t[0, epoch, tid])-ready)/1000,
                             fifo_same_task_ready_to_compute_us=max(0, int(baseline[0, epoch, tid])-base_ready)/1000,
                             candidate_start_after_first_base_compute_us=(int(t[0, epoch, tid])-first)/1000,
                             on_selected_data_chain=(epoch+1,rank,tid) in membership['global'],
                             on_selected_fifo_chain=(epoch+1,rank,tid) in membership['fifo']))
assert len(rows) == 4*17*L
summary = dict(checked_first_borrowed_sends=len(rows), borrowed_workers_per_rank=L,
    candidate_ready_to_poll_us_p50_p95_max=quantiles([r['candidate_ready_to_poll_us'] for r in rows]),
    fifo_same_task_ready_to_poll_us_p50_p95_max=quantiles([r['fifo_same_task_ready_to_poll_us'] for r in rows]),
    candidate_ready_to_compute_us_p50_p95_max=quantiles([r['candidate_ready_to_compute_us'] for r in rows]),
    fifo_same_task_ready_to_compute_us_p50_p95_max=quantiles([r['fifo_same_task_ready_to_compute_us'] for r in rows]),
    fifo_same_task_poll_begins_before_confirmed_ready=sum(r['fifo_same_task_poll_started_before_confirmed_ready'] for r in rows),
    first_sends_on_selected_data_chain=sum(r['on_selected_data_chain'] for r in rows),
    first_sends_on_selected_fifo_chain=sum(r['on_selected_fifo_chain'] for r in rows),
    limits=['One instrumented invocation per arm, same task IDs and dependencies, different worker assignment.',
            'Readiness is confirmed conservatively by all local producer signaling ends.',
            'Ready-to-poll includes dispatch, role admission, descriptor load and instrumentation; it is not isolated queue dwell.',
            'First borrowed send has no earlier timed task on that worker in the epoch.',
            'These intervals overlap across workers and must not be summed as serial runtime or promised saving.',
            'Selected modeled paths hold durations fixed, relax transport/signaling/dispatch costs, and may have ties.',
            'No absolute timestamps are compared across GPUs or across separate invocations.'])
(root / 'lender-startup-analysis.json').write_text(json.dumps(dict(summary=summary, witnesses=rows), indent=2)+'\n')
print(json.dumps(summary, indent=2))

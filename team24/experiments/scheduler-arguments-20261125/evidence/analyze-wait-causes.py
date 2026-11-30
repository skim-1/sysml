"""Assigned-profiler FIFO replay, local wait bounds, and cross-GPU DAG bound.

Uses measured task durations, not cross-GPU absolute timestamp comparisons.
All unmeasured signaling/transport/dispatch costs are relaxed to zero in the
DAG bound. Per-rank iteration boundaries remain part of the fixed workload.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import sys
import numpy as np

ROOT = Path(sys.argv[1])
INVALID = 0x7ffffffffffffffe
TAG = 0x1e00000000000000

def event_key(event):
    return ((event >> 32) & 0xffff, event & 0xffffffff, bool(event & TAG))

def overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c))

def replay(folder, rank, graph, metadata):
    csv_path = folder / f'assigned.rank{rank}.trial-00.csv'
    stat = csv_path.stat()
    signature = hashlib.sha256((str((stat.st_size, stat.st_mtime_ns))
        + json.dumps(metadata, sort_keys=True) + json.dumps(graph, sort_keys=True)).encode()).hexdigest()
    cache = folder / f'task-timings-rank{rank}.npz'
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if saved['signature'].item() == signature:
                return saved['timing'], saved['owners'], int(saved['span']), int(saved['passes'])
    W = metadata['num_workers']; S = metadata['num_local_schedulers']
    L = metadata.get('lending_blocks', 0); blocks = S // 4
    dynamic = metadata['runtime_policy'] in ('dynamic', 'dynamic_sync', 'dynamic_state')
    q, rem = divmod(W, S)
    groups = []
    for sid in range(S):
        lo = (q + 1) * sid if sid < rem else q * sid + rem
        groups.append((lo, lo + q + (sid < rem)))
    records = [[] for _ in range(W)]
    poll = [None] * W; pending = [None] * W; markers = []; origin = None; ends = []
    with (folder / f'assigned.rank{rank}.trial-00.csv').open() as f:
        reader = csv.reader(f); header = next(reader)
        ix = {k: header.index(k) for k in ('actor', 'block_id', 'event_no', 'event_type', 'start_ns', 'end_ns')}
        for row in reader:
            a, b = int(row[ix['start_ns']]), int(row[ix['end_ns']])
            if origin is None: origin = a
            a -= origin; b -= origin
            num = int(row[ix['event_no']]); kind = int(row[ix['event_type']])
            if num in (0, 4) and kind == 0: ends.append(b)
            if row[ix['actor']] != 'worker': continue
            physical = int(row[ix['block_id']])
            w = physical - (blocks - L) if dynamic and physical >= W - L else physical
            assert 0 <= w < W
            if num == 29:
                assert pending[w] is None, (folder.name, rank, w, 'missing signal before BEGIN')
                markers.append((a, w)); poll[w] = None
                continue
            if kind != 0: continue
            if num == 2:
                assert poll[w] is None
                poll[w] = (a, b)
            elif 8 <= num <= 28 or num == 31:
                assert poll[w] is not None and pending[w] is None
                ps, pe = poll[w]; poll[w] = None
                assert a >= pe
                records[w].append([a, b, 301 if num == 31 else num + 93, ps, pe, -1, -1])
                pending[w] = len(records[w]) - 1
            elif num == 3 and pending[w] is not None:
                record = records[w][pending[w]]
                assert a >= record[1]
                record[-2:] = [a, b]; pending[w] = None
    assert all(p is None for p in pending)
    markers.sort(); E = len(markers); N = len(graph['all_tasks'])
    owners = np.full((E, N), -1, np.int16); expected = [[] for _ in range(W)]
    next_worker = [lo for lo, _ in groups]
    for epoch, (_, worker) in enumerate(markers):
        sid = next(i for i, (lo, hi) in enumerate(groups) if lo <= worker < hi)
        lo, hi = groups[sid]; assert next_worker[sid] == worker
        if not metadata.get('stable_root_assignment', False):
            next_worker[sid] = lo if worker == hi - 1 else worker + 1
        for sid, (lo, hi) in enumerate(groups):
            for base in range(2, N, W):
                for j in range(lo, hi):
                    tid = base + j
                    if tid >= N: continue
                    w = next_worker[sid]; expected[w].append((epoch, tid)); owners[epoch, tid] = w
                    next_worker[sid] = lo if w == hi - 1 else w + 1
    timing = np.zeros((7, E, N), np.int64)
    for w in range(W):
        assert len(records[w]) == len(expected[w]), (folder.name, rank, w)
        for record, (epoch, tid) in zip(records[w], expected[w]):
            a, b, kind, ps, pe, ss, se = record
            assert kind == graph['all_tasks'][tid]['task_type'] and ss >= b and se >= ss
            timing[:, epoch, tid] = [a, b, ps, pe, ss, se, b - a]
    assert (timing[1, :, 2:] > timing[0, :, 2:]).all()
    np.savez_compressed(cache, signature=signature, timing=timing, owners=owners, span=max(ends), passes=E)
    return timing, owners, max(ends), E

def dependency_bound(graphs, all_timing, owners, auxiliary, workers, queued=False):
    """Longest compute-duration path, optionally with fixed-worker FIFO edges."""
    N = len(graphs[0]['all_tasks']); E = all_timing[0].shape[1]
    size = E * 4 * (N - 2)
    pred = np.full(size, -1, np.int32); cause = np.zeros(size, np.uint8)
    finish = np.zeros(size, np.int64)
    previous_end = [0] * 4; previous_end_node = [-1] * 4
    worker_end = np.zeros((4, workers), np.int64)
    worker_node = np.full((4, workers), -1, np.int32)
    best = (-1, -1)
    for epoch in range(E):
        ready = {}; seen = Counter(); event_max = {}; event_node = {}
        for rank, graph in enumerate(graphs):
            root = event_key(graph['all_tasks'][1]['trigger_event'])
            ready[root] = (previous_end[rank], previous_end_node[rank])
        for tid in range(2, N):
            for rank, graph in enumerate(graphs):
                task = graph['all_tasks'][tid]
                when, parent = previous_end[rank], previous_end_node[rank]
                selected_cause = 0
                deps = []
                if task['dependent_event'] != INVALID:
                    deps.append((event_key(task['dependent_event']), 1))
                if tid in auxiliary[rank]:
                    deps.append((event_key(auxiliary[rank][tid]), 2))
                for dep, kind in deps:
                    assert dep in ready, (epoch, rank, tid, dep, 'not topological')
                    if ready[dep][0] > when:
                        when, parent = ready[dep]; selected_cause = kind
                worker = int(owners[rank][epoch, tid])
                if queued and worker_end[rank, worker] > when:
                    when = int(worker_end[rank, worker]); parent = int(worker_node[rank, worker])
                    selected_cause = 3
                node = (epoch * 4 + rank) * (N - 2) + tid - 2
                end = when + int(all_timing[rank][6, epoch, tid])
                finish[node] = end; pred[node] = parent; cause[node] = selected_cause
                worker_end[rank, worker] = end; worker_node[rank, worker] = node
                if end > best[0]: best = (end, node)
                event = task['trigger_event']
                if event == INVALID: continue
                key = event_key(event); seen[key] += 1
                if end > event_max.get(key, -1):
                    event_max[key] = end; event_node[key] = node
                needed = graphs[key[0]]['all_events'][key[1]]['num_triggers']
                assert seen[key] <= needed
                if seen[key] == needed: ready[key] = (event_max[key], event_node[key])
        for rank, graph in enumerate(graphs):
            previous_end[rank], previous_end_node[rank] = ready[event_key(graph['all_tasks'][-1]['trigger_event'])]
    return best, pred, finish, cause

selection=set(sys.argv[2:])
report_path=ROOT/'wait-causes-and-global-bounds.json'
reports=json.loads(report_path.read_text()) if selection and report_path.exists() else []
reports=[r for r in reports if r['case'] not in selection]
for folder in sorted(ROOT.glob('profile-*')):
    if selection and folder.name not in selection: continue
    if not (folder / 'output.json').exists(): continue
    if not all((folder / f'assigned.rank{r}.trial-00.csv').exists() for r in range(4)): continue
    metadata = json.loads((folder / 'compiled/kernel_metadata_rank0.json').read_text())
    graphs = [json.loads((folder / 'compiled' / f'task_graph_rank{r}.json').read_text()) for r in range(4)]
    N = len(graphs[0]['all_tasks']); W = metadata['num_workers']
    assert all(len(g['all_tasks']) == N for g in graphs)
    all_timing = []; owners = []; spans = []; passes = []
    for rank in range(4):
        timing, owner, span, E = replay(folder, rank, graphs[rank], metadata)
        all_timing.append(timing); owners.append(owner); spans.append(span); passes.append(E)
        print('CAUSE_REPLAY', folder.name, rank, E, flush=True)
    assert len(set(passes)) == 1; E = passes[0]
    producers = defaultdict(list); auxiliary = [{} for _ in range(4)]
    for rank, graph in enumerate(graphs):
        writers = {}
        for tid, task in enumerate(graph['all_tasks'][1:], 1):
            if task['task_type'] == 107:
                local_input = task['inputs'][0]
                auxiliary[rank][tid] = writers[local_input['base_ptr'], local_input['offset']]
            if task['task_type'] != 301:
                for out in task['outputs'] or []:
                    writers[out['base_ptr'], out['offset']] = task['trigger_event']
            event = task['trigger_event']
            if event != INVALID: producers[event_key(event)].append((rank, tid))
    for key, group in producers.items():
        rank, index, remote = key
        assert len(group) == graphs[rank]['all_events'][index]['num_triggers'], (key, len(group))
    per_rank = []
    for rank, (graph, timing) in enumerate(zip(graphs, all_timing)):
        tally = Counter(); lower = []; upper = []; nlocal = nremote = 0
        for tid, task in enumerate(graph['all_tasks'][2:], 2):
            dep = task['dependent_event']
            if dep == INVALID: continue
            if dep & TAG:
                nremote += E; continue
            group = producers[event_key(dep)]
            assert all(r == rank for r, _ in group)
            if any(tid < 2 for _, tid in group):
                continue  # BEGIN's signal is control activity, not a timed compute task.
            ids = np.array([i for _, i in group], dtype=np.int64)
            ready_lo = timing[4, :, ids].max(axis=0)
            ready_hi = timing[5, :, ids].max(axis=0)
            ps = timing[2, :, tid]; pe = timing[3, :, tid]
            assert np.all(pe >= ready_lo), (folder.name, rank, tid, 'poll ended before a producer signaled')
            nlocal += E
            for epoch in range(E):
                a, b, lo, hi = int(ps[epoch]), int(pe[epoch]), int(ready_lo[epoch]), int(ready_hi[epoch])
                before = max(0, min(b, lo) - a)
                uncertainty = overlap(a, b, lo, hi)
                after = max(0, b - max(a, hi))
                assert before + uncertainty + after == b - a
                tally['before_latest_producer_signaling_start'] += before
                tally['release_uncertainty_overlap'] += uncertainty
                tally['after_all_producer_signaling_ends'] += after
                if a < lo:
                    lower.append(max(0, b - hi)); upper.append(max(0, b - lo))
                selected = max(ids, key=lambda i: timing[4, epoch, i])
                cs, ce = int(timing[0, epoch, selected]), int(timing[1, epoch, selected])
                tally['selected_producer_computing_overlap'] += overlap(a, b, cs, ce)
                tally['selected_producer_not_started_overlap'] += overlap(a, b, 0, cs)
                tally['selected_producer_finished_compute_overlap'] += max(0, b - max(a, ce))
                producer = graph['all_tasks'][selected]; pdep = producer['dependent_event']
                if pdep != INVALID and not (pdep & TAG):
                    pp = [i for r, i in producers[event_key(pdep)] if r == rank]
                    definitely_ready = max(int(timing[5, epoch, i]) for i in pp)
                    tally['selected_producer_definitely_ready_not_started_overlap'] += overlap(a, b, definitely_ready, cs)
        percentiles = lambda values: [float(x) for x in np.quantile(np.asarray(values) / 1000, [.5, .95, .99, 1])] if values else []
        per_rank.append(dict(rank=rank, local_dependency_polls=nlocal, remote_dependency_polls_unresolved=nremote,
                             definitely_blocked_local_polls=len(lower),
                             ready_to_poll_end_lower_bound_us_p50_p95_p99_max=percentiles(lower),
                             ready_to_poll_end_upper_bound_us_p50_p95_p99_max=percentiles(upper),
                             consumer_weighted_ms_per_worker={k: v / W / 1e6 for k, v in tally.items()}))

    # All edge costs other than measured task duration are relaxed to zero.
    global_best, pred, finish, causes = dependency_bound(graphs, all_timing, owners, auxiliary, W)
    queue_best, queue_pred, queue_finish, queue_causes = dependency_bound(graphs, all_timing, owners, auxiliary, W, queued=True)
    assert queue_best[0] >= global_best[0]
    size = len(pred)
    queue_path = []; node = queue_best[1]; queue_weight = 0
    cause_names = ['iteration boundary', 'declared dependency', 'local reduction guard', 'fixed-worker FIFO']
    while node >= 0:
        epoch_rank, offset = divmod(node, N - 2); epoch, rank = divmod(epoch_rank, 4); tid = offset + 2
        duration = int(all_timing[rank][6, epoch, tid]); queue_weight += duration
        queue_path.append(dict(epoch=epoch+1, rank=rank, task_id=tid,
                               task_type=graphs[rank]['all_tasks'][tid]['task_type'],
                               worker=int(owners[rank][epoch, tid]), duration_us=duration/1000,
                               predecessor_cause=cause_names[int(queue_causes[node])]))
        node = int(queue_pred[node]); assert len(queue_path) <= size
    assert queue_weight == queue_best[0]
    queue_path.reverse()
    with (folder / 'fifo-chain-tasks.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(queue_path[0])); writer.writeheader(); writer.writerows(queue_path)
    path = []; node = global_best[1]; path_weight = 0
    while node >= 0:
        epoch_rank, offset = divmod(node, N - 2); epoch, rank = divmod(epoch_rank, 4); tid = offset + 2
        duration = int(all_timing[rank][6, epoch, tid]); path_weight += duration
        task = graphs[rank]['all_tasks'][tid]
        local_gap = None
        if task['dependent_event'] != INVALID and not (task['dependent_event'] & TAG):
            group = producers[event_key(task['dependent_event'])]
            if all(r == rank and i >= 2 for r, i in group):
                ready_hi = max(int(all_timing[rank][5, epoch, i]) for _, i in group)
                local_gap = max(0, int(all_timing[rank][0, epoch, tid]) - ready_hi) / 1000
        path.append(dict(epoch=epoch + 1, rank=rank, task_id=tid,
                         task_type=graphs[rank]['all_tasks'][tid]['task_type'],
                         worker=int(owners[rank][epoch, tid]), duration_us=duration / 1000,
                         rank_local_compute_start_us=int(all_timing[rank][0, epoch, tid]) / 1000,
                         definitely_local_ready_to_compute_start_us=local_gap))
        node = int(pred[node]); assert len(path) <= size
    assert path_weight == global_best[0]
    path.reverse()
    with (folder / 'global-chain-tasks.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(path[0])); writer.writeheader(); writer.writerows(path)
    durations = [int(t[6, :, 2:].sum()) for t in all_timing]
    chain_by_type = Counter()
    ready_gaps_by_type = Counter()
    for item in path:
        chain_by_type[item['task_type']] += item['duration_us'] / 1000
        if item['definitely_local_ready_to_compute_start_us'] is not None:
            ready_gaps_by_type[item['task_type']] += item['definitely_local_ready_to_compute_start_us'] / 1000
    if (ROOT / 'local-chain-bounds.json').exists():
        local_bounds = [r['local_dependency_chain_bound_ms'] for r in json.loads((ROOT / 'local-chain-bounds.json').read_text()) if r['case'] == folder.name]
        if local_bounds: assert global_best[0] / 1e6 >= max(local_bounds)
    report = dict(case=folder.name, workers_per_gpu=W, passes=E,
                  mapped_tasks=size, all_task_types_and_signal_ranges_checked=True,
                  maximum_rank_actor_span_ms=max(spans) / 1e6,
                  per_rank_work_bounds_ms=[d / W / 1e6 for d in durations],
                  pooled_work_bound_ms=sum(durations) / (4 * W) / 1e6,
                  cross_gpu_dependency_chain_bound_ms=global_best[0] / 1e6,
                  fixed_queue_chain_bound_ms=queue_best[0] / 1e6,
                  additional_bound_from_fixed_queues_ms=(queue_best[0]-global_best[0])/1e6,
                  fifo_chain_task_count=len(queue_path),
                  fifo_chain_edge_counts=dict(Counter(r['predecessor_cause'] for r in queue_path)),
                  chain_task_count=len(path), chain_compute_ms_by_task_type=dict(chain_by_type),
                  chain_definitely_local_ready_to_start_ms_by_task_type=dict(ready_gaps_by_type),
                  cross_rank_chain_edges=sum(a['rank'] != b['rank'] for a, b in zip(path, path[1:])),
                  local_poll_attribution=per_rank,
                  limits=['Task durations are instrumented and held fixed; signaling/transport/dispatch durations are relaxed to zero.',
                          'Per-rank sequential iteration boundaries are retained.',
                          'The FIFO chain bound is specific to observed worker ownership/order; its difference from the data-DAG bound is not a predicted speedup.',
                          'Max-rank actor duration is not a clock-aligned global span.',
                          'Local wait sums count simultaneous consumers; they are not serial wall time or predicted recoverable latency.',
                          'Readiness lies inside producer signaling ranges. Detection bounds include instrumentation.',
                          'Chain ready-to-start intervals include earlier worker work, polling, barriers and profiler/runtime work; they are not isolated queue dwell or a promised speedup.',
                          'Selected producer has the latest signaling-start; the final atomic update may be from another producer.',
                          'Remote poll overlap cannot be assigned to remote producer states without additional clock constraints.'])
    reports.append(report)
    print('GLOBAL_CHAIN_BOUND', folder.name, report['cross_gpu_dependency_chain_bound_ms'], flush=True)
    (ROOT / 'wait-causes-and-global-bounds.json').write_text(json.dumps(reports, indent=2) + '\n')

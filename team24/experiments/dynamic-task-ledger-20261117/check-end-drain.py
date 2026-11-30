#!/usr/bin/env python3
"""Verify FIFO queue edges drain local sends before local END_GRAPH.

Uses actual exported graphs and mirrors the runtime's scheduler partitions,
BEGIN-task placement and continuing round-robin cursors across graph passes.
This is a CPU scheduling proof conditional on correct FIFO execution, not a
CUDA correctness check or a proof that the dynamic implementation executes
those queues faithfully.
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
INVALID = 0x7FFFFFFFFFFFFFFE
BEGIN, SEND, PARTIAL, FINAL = 10, 301, 110, 111
LAUNCH, END = 903, 910


def partition(elements, schedulers, sid):
    q, rem = divmod(elements, schedulers)
    first = (q + 1) * sid if sid < rem else q * sid + rem
    return first, first + q + (sid < rem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graphs-dir', type=Path,
                        default=HERE.parent / 'trace-attribution-20261109/graphs')
    parser.add_argument('--output', type=Path, default=HERE / 'end-drain-check.json')
    parser.add_argument('--passes', type=int, default=17)
    args = parser.parse_args()
    assert args.passes > 0
    workers, scheduler_warps = 96, 48
    files = [args.graphs_dir / f'four-long-task_graph_{r}.json' for r in range(4)]
    graphs = [json.loads(p.read_text()) for p in files]
    ranks = []
    all_send_checks = 0
    groups = [partition(workers, scheduler_warps, sid)
              for sid in range(scheduler_warps)]
    assert [w for a, b in groups for w in range(a, b)] == list(range(workers))

    for rank, graph in enumerate(graphs):
        tasks, events = graph['all_tasks'], graph['all_events']
        assert tasks[1]['task_type'] == BEGIN
        broadcast = events[tasks[1]['trigger_event'] & 0xFFFFFFFF]
        assert broadcast['event_type'] == LAUNCH
        first, last = broadcast['first_task_id'], broadcast['last_task_id']
        assert first == 2 and last == len(tasks)
        partials = [i for i, t in enumerate(tasks) if t['task_type'] == PARTIAL]
        sends = [i for i, t in enumerate(tasks) if t['task_type'] == SEND]
        finals = [i for i, t in enumerate(tasks) if t['task_type'] == FINAL]
        assert len(partials) == workers and finals == [len(tasks) - 1]
        final = finals[0]
        dependency = tasks[final]['dependent_event']
        assert dependency != INVALID
        assert {tasks[i]['trigger_event'] for i in partials} == {dependency}
        producers = {(r, i) for r, g in enumerate(graphs)
                     for i, t in enumerate(g['all_tasks'][1:], 1)
                     if t['trigger_event'] == dependency}
        assert producers == {(rank, i) for i in partials}
        assert events[dependency & 0xFFFFFFFF]['num_triggers'] == workers
        end_event = events[tasks[final]['trigger_event'] & 0xFFFFFFFF]
        assert end_event['event_type'] == END and end_event['num_triggers'] == 1

        # These positions and cursors persist between passes, as in both the
        # original scheduler and the added lending scheduler.
        next_worker = [a for a, b in groups]
        queue_positions = [0] * workers
        pass_results = []
        for epoch in range(1, args.passes + 1):
            begin_worker = next_worker[0]
            queue_positions[begin_worker] += 1
            a, b = groups[0]
            next_worker[0] = a if begin_worker == b - 1 else begin_worker + 1
            owner, position = {}, {}
            for sid, (a, b) in enumerate(groups):
                for row in range((last - first + workers - 1) // workers):
                    for slot in range(a, b):
                        tid = first + row * workers + slot
                        if tid >= last:
                            continue
                        worker = next_worker[sid]
                        assert tid not in owner
                        owner[tid], position[tid] = worker, queue_positions[worker]
                        queue_positions[worker] += 1
                        next_worker[sid] = a if worker == b - 1 else worker + 1
            assert sorted(owner) == list(range(first, last))
            worker_partial = {}
            for tid in partials:
                worker = owner[tid]
                assert worker not in worker_partial
                worker_partial[worker] = tid
            assert set(worker_partial) == set(range(workers))
            for tid in sends:
                worker = owner[tid]
                # FIFO execution creates send -> worker's partial -> final
                # reduction -> local END_GRAPH, even without that data edge.
                assert position[tid] < position[worker_partial[worker]], (
                    rank, epoch, worker, tid, worker_partial[worker])
            # Final reduce also comes after its own partial in the FIFO queue.
            assert position[worker_partial[owner[final]]] < position[final]
            all_send_checks += len(sends)
            pass_results.append({
                'pass': epoch, 'begin_worker': begin_worker,
                'workers_with_exactly_one_partial': len(worker_partial),
                'sends_ordered_before_their_worker_partial': len(sends),
                'all_sends_happen_before_local_END_via_FIFO_and_data_edges': True,
            })
        ranks.append({
            'rank': rank, 'tasks': len(tasks), 'sends_per_pass': len(sends),
            'partial_ids': [min(partials), max(partials)], 'final_task': final,
            'partial_completion_event': dependency,
            'end_event': tasks[final]['trigger_event'], 'passes': pass_results,
        })
    result = {
        'cpu_only': True, 'passed': True, 'workers': workers,
        'scheduler_warps': scheduler_warps, 'graph_passes': args.passes,
        'ranks': ranks, 'total_send_order_checks': all_send_checks,
        'inputs': [{'file': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                   for p in files],
        'conclusion': 'FIFO queue edges plus partial-argmax dependencies drain '
                      'every local send before local END_GRAPH for all checked passes.',
        'limits': 'Conditional on execution faithfully preserving the generated '
                  'per-worker FIFO queues and task completion semantics. Does '
                  'not prove the dynamic implementation, memory visibility or '
                  'task arithmetic correct. Data-DAG-only absence of a send-to-END '
                  'edge is not an actual race witness for this FIFO graph.',
    }
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f'PASS: {len(graphs)} ranks x {args.passes} passes; '
          f'{all_send_checks:,} sends ordered before local END_GRAPH')
    print(args.output)


if __name__ == '__main__':
    main()

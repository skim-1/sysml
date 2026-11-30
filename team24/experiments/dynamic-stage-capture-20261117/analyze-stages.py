#!/usr/bin/env python3
"""Compare diagnostic stage fingerprints; not a performance measurement.

Run: python analyze-stages.py /path/to/run
Required snapshots: __stage_records, __stage_meta, __stage_active.
"""
from pathlib import Path
from collections import defaultdict, Counter
import bisect
import csv
import json
import sys
import numpy as np

REF = [151667, 198, 32313]
PREFIX_LIMIT = 2
OUTPUT_KINDS = (1, 3)


def snapshot_path(folder, trial, name):
    p = Path(trial['snapshots'][name])
    return p if p.exists() else folder / 'snapshots' / p.name


def load_capture(folder, trial, graph):
    n = len(graph['all_tasks'])
    meta = np.fromfile(snapshot_path(folder, trial, '__stage_meta'), np.int32).reshape(n, 7)
    active = np.fromfile(snapshot_path(folder, trial, '__stage_active'), np.uint32)
    raw = np.fromfile(snapshot_path(folder, trial, '__stage_records'), np.uint64)
    assert len(active) and raw.size % (len(active) * 2) == 0
    records = raw.reshape(len(active), -1, 2)
    assert np.all(meta[meta[:, 1] >= 0, 1] < records.shape[1])
    if '__event_counters' in trial['snapshots']:
        counters = np.fromfile(snapshot_path(folder, trial, '__event_counters'), np.uint64)
        passes = int(counters[graph['all_tasks'][1]['trigger_event'] & 0xFFFFFFFF])
    else:
        nz = np.flatnonzero(active)
        passes = int(nz[-1]) if len(nz) else 0
    return {'meta': meta, 'active': active, 'records': records, 'passes': passes}


def hash_value(capture, epoch, slot):
    if slot < 0 or epoch >= len(capture['active']):
        return None
    value = capture['records'][epoch, slot]
    return [int(value[0]), int(value[1])] if value.any() else None


def safe_limit(tokens, passes, epochs):
    matched = 0
    for actual, wanted in zip(tokens[:PREFIX_LIMIT], REF[:PREFIX_LIMIT]):
        if actual != wanted:
            break
        matched += 1
    return min(15 + matched, passes, epochs - 1)


def tensor_key(tensor):
    return tensor['base_ptr'], int(tensor.get('offset', 0))


def task_info(graph, meta, task_id):
    t = graph['all_tasks'][task_id]
    tensors = t.get('outputs') or []
    return {
        'task': int(task_id), 'type': int(t['task_type']),
        'output_base': tensors[0]['base_ptr'] if tensors else None,
        'output_offset': tensors[0].get('offset', 0) if tensors else None,
        'kind': int(meta[task_id, 0]), 'base_slot': int(meta[task_id, 1]),
        'rows': int(meta[task_id, 2]), 'cols': int(meta[task_id, 3]),
        'row_stride': int(meta[task_id, 4]),
        'request_row': int(meta[task_id, 6]),
    }


def task_valid(graph, capture, epoch, task_id):
    m = capture['meta'][task_id]
    if not (m[0] and m[1] >= 0 and m[2] > 0 and m[3] > 0):
        return False
    active = int(capture['active'][epoch])
    if active == 0:
        return False
    if graph['all_tasks'][task_id]['task_type'] == 119 and m[6] >= active:
        return False
    return True


def compare_outputs(graph, current, gold, limit):
    m, gm = current['meta'], gold['meta']
    ids = np.flatnonzero(np.isin(m[:, 0], OUTPUT_KINDS) & (m[:, 1] >= 0)
                         & np.isin(gm[:, 0], OUTPUT_KINDS) & (gm[:, 1] >= 0))
    bad, missing, compared = [], 0, 0
    total_bad = 0
    for epoch in range(1, limit + 1):
        valid = np.array([task_valid(graph, current, epoch, int(t))
                          and task_valid(graph, gold, epoch, int(t)) for t in ids])
        valid_ids = ids[valid]
        a = current['records'][epoch, m[valid_ids, 1]]
        b = gold['records'][epoch, gm[valid_ids, 1]]
        recorded = a.any(axis=1) & b.any(axis=1)
        missing += int((~recorded).sum())
        compared += int(recorded.sum())
        different = recorded & np.any(a != b, axis=1)
        total_bad += int(different.sum())
        for index in np.flatnonzero(different)[:max(0, 10 - len(bad))]:
            tid = int(valid_ids[index])
            item = task_info(graph, m, tid)
            item.update(epoch=epoch, active=int(current['active'][epoch]),
                        observed_hash=[int(x) for x in a[index]],
                        fifo_hash=[int(x) for x in b[index]])
            bad.append(item)
    return {'compared_output_hashes': compared, 'different_output_hashes': total_bad,
            'missing_expected_output_hashes': missing,
            'first_different_output': bad[0] if bad else None,
            'first_10_different_outputs': bad}


def graph_indices(graphs):
    outgoing, outputs = [], []
    incoming = defaultdict(list)
    for rank, graph in enumerate(graphs):
        out = defaultdict(list)
        for tid, task in enumerate(graph['all_tasks']):
            tensors = task.get('outputs') or []
            if tensors and task['task_type'] != 301:
                out[tensor_key(tensors[0])].append(tid)
            if task['task_type'] == 301:
                incoming[int(task['trigger_event'])].append((rank, tid))
        outputs.append(out)
    return outputs, incoming


def producer_for(outputs, graph, tensor, before):
    ids = outputs.get(tensor_key(tensor), [])
    index = bisect.bisect_left(ids, before) - 1
    return ids[index] if index >= 0 else None


def hash_shapes_compatible(captures, a_rank, a_task, b_rank, b_task, epoch):
    a, b = captures[a_rank], captures[b_rank]
    ma, mb = a['meta'][a_task], b['meta'][b_task]
    return (min(int(ma[2]), int(a['active'][epoch])) ==
            min(int(mb[2]), int(b['active'][epoch])) and int(ma[3]) == int(mb[3]))


def check_reductions(graphs, captures, gold, limits, outputs, incoming):
    counts = Counter()
    witnesses = []
    first = None
    reductions = [np.flatnonzero(c['meta'][:, 0] == 3).tolist() for c in captures]
    # Iterate epoch then logical task ID then rank. This is graph order, not
    # measured wall-clock order across independently clocked GPUs.
    for epoch in range(1, max(limits, default=0) + 1):
        ids = sorted(set(t for tasks in reductions for t in tasks))
        for tid in ids:
            for rank, graph in enumerate(graphs):
                cap = captures[rank]
                if epoch > limits[rank] or tid >= len(graph['all_tasks']):
                    continue
                if cap['meta'][tid, 0] != 3 or not task_valid(graph, cap, epoch, tid):
                    continue
                task = graph['all_tasks'][tid]
                base = int(cap['meta'][tid, 1])
                local_tensor = (task.get('inputs') or [None])[0]
                if local_tensor is None:
                    continue
                local_producer = producer_for(outputs[rank], graph, local_tensor, tid)
                local_in = hash_value(cap, epoch, base + 1)
                local_post = None
                if local_producer is not None:
                    local_post = hash_value(cap, epoch, int(cap['meta'][local_producer, 1]))
                links = []
                expected_sources = incoming.get(int(task['dependent_event']), [])
                for sender, send_tid in expected_sources:
                    if sender == rank or epoch > limits[sender]:
                        continue
                    send_graph, send_cap = graphs[sender], captures[sender]
                    send_task = send_graph['all_tasks'][send_tid]
                    if send_cap['meta'][send_tid, 0] != 2:
                        counts['send_stage_missing_or_unsupported'] += 1
                        continue
                    recv_hash = hash_value(cap, epoch, base + 2 + sender)
                    before_send = hash_value(send_cap, epoch, int(send_cap['meta'][send_tid, 1]))
                    producer = producer_for(outputs[sender], send_graph,
                                            send_task['inputs'][0], send_tid)
                    post_compute = None
                    fifo_post = None
                    if producer is not None:
                        post_compute = hash_value(send_cap, epoch, int(send_cap['meta'][producer, 1]))
                        fifo_post = hash_value(gold[sender], epoch,
                                               int(gold[sender]['meta'][producer, 1]))
                    compatible = hash_shapes_compatible(captures, rank, tid,
                                                         sender, send_tid, epoch)
                    send_dep = int(send_task['dependent_event'])
                    producer_event_matches = (producer is not None and
                        int(send_graph['all_tasks'][producer]['trigger_event']) == send_dep)
                    link = {
                        'sender_rank': sender, 'send_task': send_tid,
                        'producer_task': producer,
                        'producer_trigger_matches_send_dependency': producer_event_matches,
                        'input_base': send_task['inputs'][0]['base_ptr'],
                        'input_offset': send_task['inputs'][0].get('offset', 0),
                        'compatible_hash_shapes': compatible,
                        'post_compute_hash': post_compute, 'before_send_hash': before_send,
                        'incoming_hash': recv_hash, 'fifo_post_compute_hash': fifo_post,
                        'source_matches_post_compute': (before_send == post_compute)
                            if before_send is not None and post_compute is not None and compatible else None,
                        'incoming_matches_before_send': (recv_hash == before_send)
                            if recv_hash is not None and before_send is not None and compatible else None,
                        'post_compute_matches_fifo': (post_compute == fifo_post)
                            if post_compute is not None and fifo_post is not None and compatible else None,
                    }
                    links.append(link)
                    counts['remote_input_checks'] += 1
                    if link['source_matches_post_compute'] is False:
                        counts['send_source_differs_from_post_compute'] += 1
                    if link['incoming_matches_before_send'] is False:
                        counts['incoming_differs_from_before_send'] += 1
                local_matches = local_in == local_post if local_in is not None and local_post is not None else None
                counts['reductions_checked'] += 1
                counts['local_inputs_checked'] += int(local_matches is not None)
                counts['local_input_differs_from_post_compute'] += int(local_matches is False)
                missing_remote = len(links) != len(graphs) - 1
                counts['reductions_without_all_remote_links'] += int(missing_remote)
                source_ok = (not missing_remote and len(links) == len(graphs) - 1 and
                             all(x['source_matches_post_compute'] is True for x in links))
                incoming_bad = any(x['incoming_matches_before_send'] is False for x in links)
                suspect = source_ok and incoming_bad
                if suspect:
                    counts['reductions_with_matching_sources_but_different_incoming'] += 1
                any_bad = incoming_bad or local_matches is False or any(
                    x['source_matches_post_compute'] is False for x in links)
                if any_bad and len(witnesses) < 10:
                    info = task_info(graph, cap['meta'], tid)
                    info.update(epoch=epoch, rank=rank, local_producer_task=local_producer,
                                local_input_hash=local_in, local_post_compute_hash=local_post,
                                local_input_matches_post_compute=local_matches,
                                sources_match_but_incoming_differs=suspect, remote_links=links)
                    witnesses.append(info)
                    if suspect and first is None:
                        first = info
                elif suspect and first is None:
                    info = task_info(graph, cap['meta'], tid)
                    info.update(epoch=epoch, rank=rank, local_producer_task=local_producer,
                                sources_match_but_incoming_differs=True, remote_links=links)
                    first = info
    return {'counts': dict(counts), 'first_matching_sources_bad_incoming': first,
            'first_10_input_mismatch_witnesses': witnesses}


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    cases = [p for p in sorted(root.iterdir()) if p.is_dir() and (p / 'output.json').exists()]
    base = root / '1-fifo-w100-b1'
    assert base in cases, 'Completed FIFO baseline case is required'
    gold = []
    gold_indices = []
    for rank in range(4):
        graph = json.loads((base / 'compiled' / f'task_graph_rank{rank}.json').read_text())
        trials = json.loads((base / f'rank{rank}.trials.json').read_text())['trials']
        matches = [i for i, t in enumerate(trials) if t['token_ids_by_request'][0] == REF]
        assert matches, f'No correct-token FIFO baseline for rank {rank}'
        index = matches[0]
        gold_indices.append(index)
        gold.append(load_capture(base, trials[index], graph))
    rank_rows, comm_rows, statuses = [], [], []
    for folder in cases:
        graphs = [json.loads((folder / 'compiled' / f'task_graph_rank{r}.json').read_text()) for r in range(4)]
        trials = [json.loads((folder / f'rank{r}.trials.json').read_text())['trials'] for r in range(4)]
        assert len(set(map(len, trials))) == 1
        indices, incoming = graph_indices(graphs)
        for trial_index in range(len(trials[0])):
            caps = [load_capture(folder, trials[r][trial_index], graphs[r]) for r in range(4)]
            limits = []
            for rank in range(4):
                trial, cap = trials[rank][trial_index], caps[rank]
                tokens = trial['token_ids_by_request'][0]
                limit = safe_limit(tokens, cap['passes'], len(cap['active']))
                limit = min(limit, gold[rank]['passes'], len(gold[rank]['active']) - 1)
                limits.append(limit)
                result = compare_outputs(graphs[rank], cap, gold[rank], limit)
                rank_rows.append(dict(case=folder.name, trial=trial_index, rank=rank,
                    passes=cap['passes'], safe_epoch_limit=limit, tokens=tokens,
                    tokens_match_fifo=tokens == REF,
                    active_rows_match_fifo=bool(np.array_equal(cap['active'][1:limit+1], gold[rank]['active'][1:limit+1])),
                    **result))
            comm = check_reductions(graphs, caps, gold, limits, indices, incoming)
            comm_rows.append(dict(case=folder.name, trial=trial_index, **comm))
        if (folder / 'exit-code.txt').exists():
            statuses.append(dict(case=folder.name, exit_code=int((folder/'exit-code.txt').read_text())))
    summary = {}
    for case in sorted({r['case'] for r in rank_rows}):
        rr = [r for r in rank_rows if r['case'] == case]
        cc = [r for r in comm_rows if r['case'] == case]
        summary[case] = {
            'invocations': len({r['trial'] for r in rr}),
            'incorrect_token_invocations': len({r['trial'] for r in rr if not r['tokens_match_fifo']}),
            'rank_trials': len(rr),
            'rank_trials_with_output_differences': sum(r['different_output_hashes'] > 0 for r in rr),
            'different_output_hashes': sum(r['different_output_hashes'] for r in rr),
            'missing_expected_output_hashes': sum(r['missing_expected_output_hashes'] for r in rr),
            'reduction_input_counts': dict(sum((Counter(r['counts']) for r in cc), Counter())),
        }
    result = {'reference_tokens': REF, 'gold_trial_indices_by_rank': gold_indices,
              'summary': summary, 'statuses': statuses,
              'rank_trials': rank_rows, 'communication_trials': comm_rows,
              'limits': [
                  'First means lexicographic (epoch, task ID), not measured cross-GPU wall-clock order.',
                  'Compare prompt epochs 1-15; extend to 16/17 only when the preceding generated token prefix matches FIFO.',
                  'Fingerprints can collide; equality does not prove byte-for-byte equality.',
                  'Captures change execution timing. Different incoming hashes are a diagnostic witness, not a speed measurement.',
                  'Post-compute, before-send and reduction-input hashes sample memory at different times; mismatches locate a lifetime/visibility problem but do not alone name its writer.',
              ]}
    (root / 'stage-analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    with (root / 'stage-first-differences.csv').open('w', newline='') as f:
        fields = ['case','trial','rank','passes','safe_epoch_limit','tokens_match_fifo',
                  'different_output_hashes','missing_expected_output_hashes','first_epoch',
                  'first_task','first_type','output_base','output_offset']
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for row in rank_rows:
            first = row['first_different_output'] or {}
            writer.writerow({**{k: row[k] for k in fields if k in row},
                'first_epoch': first.get('epoch'), 'first_task': first.get('task'),
                'first_type': first.get('type'), 'output_base': first.get('output_base'),
                'output_offset': first.get('output_offset')})
    with (root / 'stage-reduction-inputs.csv').open('w', newline='') as f:
        fields = ['case','trial','reductions_checked','remote_input_checks',
                  'send_source_differs_from_post_compute','incoming_differs_from_before_send',
                  'local_input_differs_from_post_compute',
                  'reductions_with_matching_sources_but_different_incoming']
        writer = csv.DictWriter(f, fieldnames=fields);writer.writeheader()
        for row in comm_rows:
            writer.writerow({k: row.get(k, row['counts'].get(k, 0)) for k in fields})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

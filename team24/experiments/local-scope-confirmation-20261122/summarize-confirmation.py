"""Summarize independent processes, retaining numerical failures and all samples."""
from pathlib import Path
import json
import statistics as st
import sys

root = Path(sys.argv[1])
latency = json.loads((root / 'latency-summary.json').read_text())
correct = json.loads((root / 'correctness-analysis.json').read_text())
rows = correct['rank_trials']

def valid(row):
    return (row['matches_fifo'] and row['counter_mismatch_count'] == 0
            and row['bad_partial_count'] == 0
            and row['attention_reduction_mismatching_elements'] == 0
            and row['mlp_reduction_mismatching_elements'] == 0
            and len(row.get('same_prefix_comparison', {})) == 4
            and all(v['mismatching_elements'] == 0
                    for v in row['same_prefix_comparison'].values()))

cases = {}
for row in latency:
    checks = [r for r in rows if r['case'] == row['case']]
    cases[row['case']] = dict(row, numerical_checks_passed=bool(checks) and all(map(valid, checks)),
                             checked_rank_trials=len(checks))
holdouts = {}
for kind in ['reference', 'fast']:
    records = sorted([r for name, r in cases.items()
                      if name.startswith('repeat-') and name.endswith('-' + kind)],
                     key=lambda r: int(r['case'].split('-')[1]))
    values = [r['median_max_rank_ms'] for r in records]
    assert values and all(r['numerical_checks_passed'] for r in records), (kind, records)
    holdouts[kind] = dict(independent_processes=len(values), process_medians_ms=values,
                          median_process_median_ms=st.median(values),
                          process_median_min_ms=min(values), process_median_max_ms=max(values),
                          measured_invocations=sum(r['measured_invocations'] for r in records))
reference = holdouts['reference']['median_process_median_ms']
candidate = holdouts['fast']['median_process_median_ms']
pairs = []
for left in [1, 3, 5, 7]:
    pair = [r for name, r in cases.items()
            if name.startswith(f'repeat-{left}-') or name.startswith(f'repeat-{left + 1}-')]
    if len(pair) == 2:
        a = next(r for r in pair if r['case'].endswith('-reference'))
        b = next(r for r in pair if r['case'].endswith('-fast'))
        pairs.append(dict(processes=[a['case'], b['case']],
                          reference_minus_candidate_ms=a['median_max_rank_ms'] - b['median_max_rank_ms']))
summary = dict(units='milliseconds', sample='Per-invocation maximum of four rank CUDA-event durations',
               selection_samples_excluded=True, holdouts=holdouts,
               reference_minus_candidate_ms=reference - candidate,
               latency_reduction_percent=100 * (reference - candidate) / reference,
               speedup_ratio=reference / candidate,
               adjacent_process_pairs=pairs,
               all_captured_rank_trials=len(rows), bad_rank_trials=sum(not valid(r) for r in rows),
               cases=cases,
               limit='One model, one prompt, batch 1, four GPUs. Four rank times are not independent samples. A favorable median alone does not establish a repeatable speedup.')
(root / 'confirmation-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps({k: v for k, v in summary.items() if k != 'cases'}, indent=2))

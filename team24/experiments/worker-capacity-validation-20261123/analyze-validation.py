"""Prespecified eight-pair analysis; reject incomplete or incorrect runs."""
from pathlib import Path
import csv
import json
import statistics as st
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
evidence = root / 'evidence' if (root / 'evidence').exists() else root
subprocess.run([sys.executable, str(root / 'check-complete.py'), str(evidence)], check=True)
plan = json.loads((root / 'validation-plan.json').read_text())
latency = {r['case']: r for r in json.loads((root / 'latency-summary.json').read_text())}
correct = json.loads((root / 'correctness-analysis.json').read_text())['rank_trials']
for row in correct:
    assert (row['matches_fifo'] and row['counter_mismatch_count'] == 0 and row['bad_partial_count'] == 0
            and row['attention_reduction_mismatching_elements'] == 0
            and row['mlp_reduction_mismatching_elements'] == 0
            and len(row.get('same_prefix_comparison', {})) == 4
            and all(x['mismatching_elements'] == 0 for x in row['same_prefix_comparison'].values())), row
graphs = json.loads((root / 'identical-task-graphs.json').read_text())
assert len(graphs) == 68 and all(r['exactly_matches_reference_graph'] for r in graphs)
rows = []; diffs = []; reference = []; candidate = []
for pair, order in enumerate(plan['orders'], 1):
    cases = {kind: f'repeat-{(pair - 1) * 2 + offset}-{kind}' for offset, kind in enumerate(order, 1)}
    a = latency[cases['reference']]['median_max_rank_ms']
    b = latency[cases['fast']]['median_max_rank_ms']
    reference.append(a); candidate.append(b); diffs.append(a - b)
    rows.append(dict(pair=pair, first_condition=order[0], reference_case=cases['reference'],
                     candidate_case=cases['fast'], reference_ms=a, candidate_ms=b,
                     reference_minus_candidate_ms=a - b))
assert len(diffs) == 8
mean = st.mean(diffs); se = st.stdev(diffs) / np.sqrt(8)
t_critical_df7 = 2.364624251592784
interval = [mean - t_critical_df7 * se, mean + t_critical_df7 * se]
outcome = 'supports lower candidate latency on this workload' if interval[0] > 0 else 'supports higher candidate latency on this workload' if interval[1] < 0 else 'inconclusive: paired interval includes zero'
summary = dict(pairs=8, holdout_processes=16, measured_holdout_invocations=480,
               checked_rank_trials=len(correct), bad_rank_trials=0, identical_graph_checks=len(graphs),
               reference_process_medians_ms=reference, candidate_process_medians_ms=candidate,
               reference_mean_of_process_medians_ms=st.mean(reference), candidate_mean_of_process_medians_ms=st.mean(candidate),
               reference_median_of_process_medians_ms=st.median(reference), candidate_median_of_process_medians_ms=st.median(candidate),
               primary_mean_paired_reduction_ms=mean, primary_paired_t_95ci_ms=interval,
               relative_reduction_of_mean_process_medians_percent=100 * mean / st.mean(reference),
               candidate_faster_pairs=sum(d > 0 for d in diffs), interpretation=outcome,
               limits='One Qwen3-8B prompt, batch 1, four A100s, same task graph. Paired t interval assumes independent pairs and a suitable mean-difference sampling model. No universal scheduler speedup is established.')
(root / 'validation-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
with (root / 'paired-results.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={'width_ratios': [1, 1.3]})
for a, b in zip(reference, candidate): axes[0].plot([0, 1], [a, b], color='#aaa', lw=1, alpha=.8)
axes[0].scatter(np.zeros(8), reference, color='#b31b1b', zorder=3, label='Reference')
axes[0].scatter(np.ones(8), candidate, color='#337ebd', zorder=3, label='Candidate')
axes[0].set(xticks=[0, 1], xticklabels=['FIFO\n100 workers / 8 OS', 'FIFO\n106 workers / 2 OS'],
            ylabel='Process median invocation latency (ms)', title='Eight randomized process pairs')
axes[0].margins(x=.25)
axes[1].axvline(0, color='#777', ls='--', lw=1)
axes[1].scatter(diffs, np.arange(1, 9), color='#337ebd')
axes[1].errorbar(mean, 10, xerr=t_critical_df7 * se, fmt='D', color='#b31b1b', capsize=5)
axes[1].set(yticks=list(range(1, 9)) + [10], yticklabels=[f'Pair {i}' for i in range(1, 9)] + ['Mean + 95% CI'],
            xlabel='Reference − candidate (ms)\nPositive values favor candidate', title=f'Paired mean: {mean:.3f} ms [{interval[0]:.3f}, {interval[1]:.3f}]')
axes[1].invert_yaxis(); axes[1].grid(axis='x', alpha=.2)
fig.suptitle('Uninstrumented confirmation: 30 measured invocations per process')
fig.tight_layout(); fig.savefig(root / 'paired-validation.png', dpi=200); fig.savefig(root / 'paired-validation.pdf')
print(json.dumps(summary, indent=2))

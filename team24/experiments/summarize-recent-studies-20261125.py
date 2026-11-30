"""Plot completed within-allocation paired estimates, without pooling timings."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
state = json.loads((p / 'hillclimb-active-20261125.json').read_text())
labels = {
    36: 'Explicit global counter addressing',
    39: 'Packed task counts',
    42: 'Separate scheduler device functions',
    46: 'Dependency-poll backoff',
    48: 'Stable root assignment',
    52: 'Scheduler configuration references',
    54: 'Spaced readiness counters',
    60: '32-bit local counter instructions',
}
rows = []
for a in state['completed_studies']:
    a = {**a, **a.get('result', {})}
    n = a.get('study')
    if n is None and a.get('remote', '').endswith('-36'):
        n = 36
    if n not in labels:
        continue
    checks = a.get('checks_passed')
    if checks is None:
        validation = p.parent / a['local'] / 'runtime-config-validation.json'
        checks = json.loads(validation.read_text())['checked_rank_trials']
    rows.append(dict(study=n, experiment=labels[n],
                     paired_benefit_ms=a['mean_benefit_ms'],
                     lower_ms=a['interval_ms'][0], upper_ms=a['interval_ms'][1],
                     rank_trial_checks=checks, decision=a['decision'],
                     report=a['report']))
rows.sort(key=lambda r: r['study'])
with (p / 'recent-experiment-results-20261125.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
fig, ax = plt.subplots(figsize=(10.5, 5.7))
for i, r in enumerate(rows):
    mean, lo, hi = (r[k] for k in ('paired_benefit_ms', 'lower_ms', 'upper_ms'))
    color = '#b31b1b' if hi < 0 else '#596a73'
    ax.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], fmt='o',
                color=color, capsize=4)
ax.axvline(0, color='#222', lw=1)
ax.set(yticks=range(len(rows)), yticklabels=[r['experiment'] for r in rows],
       xlabel='Within-allocation mean paired benefit (ms); positive = faster',
       title='Recent completed studies: paired timing estimates')
ax.invert_yaxis()
ax.spines[['top', 'right']].set_visible(False)
fig.text(.5, .015,
         '12 fresh process pairs per study. 95% t intervals. Separate allocations; no cross-node timing comparison.',
         ha='center', fontsize=9)
fig.tight_layout(rect=(0, .045, 1, 1))
fig.savefig(p / 'recent-experiment-results-20261125.png', dpi=160, bbox_inches='tight')
plt.close(fig)
print('Saved', len(rows), 'completed paired estimates; timings are not pooled across allocations.')

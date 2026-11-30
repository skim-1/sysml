"""Scientific figure of nested bounds; segments are not causal loss estimates."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
rows = json.loads((p / 'wait-causes-and-global-bounds.json').read_text())
rows.sort(key=lambda r: r['case'] != 'profile-reference')
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(10.5, 4.2))
labels = ['Task work / total workers', 'Additional data-dependency bound',
          'Additional fixed-queue bound', 'Residual to maximum rank span']
colors = ['#159f7d', '#337ebd', '#8070b5', '#c8c8c8']
names = []
for index, row in enumerate(rows):
    work = row['pooled_work_bound_ms']; dag = row['cross_gpu_dependency_chain_bound_ms']
    fifo = row['fixed_queue_chain_bound_ms']; span = row['maximum_rank_actor_span_ms']
    values = [work, dag - work, fifo - dag, span - fifo]
    assert min(values) >= 0
    left = 0
    for value, color, label in zip(values, colors, labels):
        ax.barh(index, value, left=left, color=color, label=label if index == 0 else None)
        if value > 5: ax.text(left + value / 2, index, f'{value:.2f}', ha='center', va='center')
        left += value
    names.append(('Reference' if row['case'] == 'profile-reference' else 'Candidate')
                 + f"\n{row['workers_per_gpu']} workers/GPU")
ax.set(yticks=range(len(rows)), yticklabels=names, xlabel='Instrumented milliseconds',
       title='Nested bounds with measured task durations held fixed')
ax.invert_yaxis()
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.31), ncol=2, frameon=False, fontsize=9)
fig.text(.5, .015, 'Queue bounds apply to observed FIFO ownership. Segments are not recoverable overhead.\nMaximum rank duration is not a clock-aligned global span.', ha='center', fontsize=9)
fig.subplots_adjust(left=.15, right=.99, top=.86, bottom=.37)
fig.savefig(p / 'nested-bounds.png', dpi=200); fig.savefig(p / 'nested-bounds.pdf')
print('Saved nested-bounds.png and PDF')

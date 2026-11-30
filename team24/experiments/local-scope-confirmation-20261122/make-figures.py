"""Regenerate figures and CSVs from saved measured trials; no invented samples."""
from pathlib import Path
import csv
import json
import statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 180})
colors = ['#eeeeee', '#a3a7ad', '#e6ad00', '#e87500', '#159f7d', '#337ebd', '#8070b5', '#9a681e']
names = ['Other', 'Queue/load', 'Dependency poll', 'Block barrier',
         'Compute task', 'Communication task', 'Completion signaling', 'Nested local guard']
samples = []
for dirname in ['scheduler-hillclimb-20261122', 'queue-publication-20261122',
                'scheduler-confirmation-20261122', 'polling-hillclimb-20261122', 'polling-fifo-confirmation-20261122', 'local-scope-confirmation-20261122', 'worker-capacity-20261122']:
    folder = ROOT.parent / dirname
    evidence = folder / 'evidence'
    if not evidence.exists():
        continue
    correctness = folder / 'correctness-analysis.json'
    checks = json.loads(correctness.read_text())['rank_trials'] if correctness.exists() else []
    for case in sorted(evidence.iterdir()):
        if not case.is_dir() or case.name.startswith('profile-') or not (case / 'output.json').exists():
            continue
        ranks = [json.loads((case / f'rank{rank}.trials.json').read_text())['trials'] for rank in range(4)]
        for index, trial in enumerate(ranks[0]):
            if trial['measured']:
                values = [ranks[rank][index]['gpu_elapsed_ms'] for rank in range(4)]
                checked = [r for r in checks if r['case'] == case.name and r['trial'] == index]
                valid = len(checked) == 4 and all(
                    r['matches_fifo'] and r['counter_mismatch_count'] == 0 and r['bad_partial_count'] == 0
                    and r['attention_reduction_mismatching_elements'] == 0
                    and r['mlp_reduction_mismatching_elements'] == 0
                    and len(r.get('same_prefix_comparison', {})) == 4
                    and all(v['mismatching_elements'] == 0 for v in r['same_prefix_comparison'].values())
                    for r in checked)
                samples.append(dict(round=dirname, case=case.name, invocation=index,
                                    max_rank_ms=max(values), numerically_valid=valid,
                                    **{f'rank{rank}_ms': value for rank, value in enumerate(values)}))
if samples:
    with (ROOT / 'all-measured-invocations.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(samples[0]))
        writer.writeheader(); writer.writerows(samples)

if (ROOT / 'local-chain-bounds.json').exists():
    bound_root = ROOT
    accounting = json.loads((bound_root / 'profile-accounting.json').read_text())
    bounds = json.loads((bound_root / 'local-chain-bounds.json').read_text())
    baseline_name = 'profile-reference' if any(r['case'] == 'profile-reference' for r in accounting) else 'profile-baseline'
    base = sorted([r for r in accounting if r['case'] == baseline_name], key=lambda r: r['rank'])
    chain = sorted([r for r in bounds if r['case'] == baseline_name], key=lambda r: r['rank'])
    x = np.arange(4)
    work = np.array([r['work_bound_ms'] for r in base])
    local = np.array([r['local_dependency_chain_bound_ms'] for r in chain])
    span = np.array([r['trace_actor_span_ms'] for r in base])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(x, work, color='#159f7d', label='Task work / 100 workers')
    ax.bar(x, local - work, bottom=work, color='#337ebd', label='Additional local-chain bound')
    ax.bar(x, span - local, bottom=local, color='#e6ad00', label='Span above local-chain bound')
    for i in x:
        ax.text(i, work[i] / 2, f'{work[i]:.1f}', ha='center', color='white')
        ax.text(i, local[i] + 2, f'chain {local[i]:.1f}', ha='center', fontsize=9)
    ax.set(xticks=x, xticklabels=[f'GPU {i}' for i in x], ylabel='Instrumented milliseconds',
           title='Local dependency chains tighten the work-only lower bound', ylim=(0, max(span) * 1.13))
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=1, frameon=False)
    fig.text(.5, .015, 'Remote dependencies are relaxed. Fixed measured durations; no predicted speedup.',
             ha='center', fontsize=9)
    fig.subplots_adjust(bottom=.29)
    fig.savefig(ROOT / 'local-chain-bounds.png'); plt.close(fig)

current = [r for r in samples if r['round'] == ROOT.name]
groups = {}
for r in current:
    groups.setdefault(r['case'], []).append(r['max_rank_ms'])
if groups:
    selection = json.loads((ROOT / 'fast-selection.json').read_text()) if (ROOT / 'fast-selection.json').exists() else None
    labels = [('original-fifo-start', 'Original FIFO (start)'), ('compile-reference', 'Screen: stable placement'),
              ('compile-sleep', 'Screen: skip successful sleep'), ('compile-signals', 'Screen: signal fast path'),
              ('compile-both', 'Screen: both'), ('compile-gpuscope', 'Screen: GPU-local acquire'), ('compile-s4', 'Screen: 4 scheduler CTAs'), ('compile-s2', 'Screen: 2 scheduler CTAs'), ('compile-static104', 'Screen: FIFO, 104 workers / 4 OS'), ('compile-static106', 'Screen: FIFO, 106 workers / 2 OS'), ('compile-dynamic104', 'Screen: lending, 104 peak workers'), ('compile-dynamic102', 'Screen: lending, 102 peak workers')]
    labels += [(key, key.replace('repeat-', 'Holdout ').replace('-reference', ': reference').replace('-fast', ': candidate'))
               for key in sorted(groups) if key.startswith('repeat-')]
    labels += [('original-fifo-end', 'Original FIFO (end)')]
    labels = [(key, label) for key, label in labels if key in groups]
    fig, ax = plt.subplots(figsize=(10, max(4, .36 * len(labels) + 1.6)))
    for i, (key, label) in enumerate(labels):
        values = np.array(groups[key]); color = '#b31b1b' if 'fifo' in key or 'reference' in key else '#337ebd'
        ax.scatter(values, np.full(len(values), i), color=color, alpha=.28, s=18)
        median = st.median(values)
        ax.plot(median, i, '|', color='black', markersize=15, markeredgewidth=2)
        ax.annotate(f'{median:.3f}', (max(values), i), xytext=(7, 0), textcoords='offset points', va='center', fontsize=9)
    ax.set(yticks=range(len(labels)), yticklabels=[label for _, label in labels],
           xlabel='Uninstrumented invocation latency: maximum rank CUDA-event time (ms)',
           title='Screening and independent-process confirmation')
    ax.invert_yaxis(); ax.grid(axis='x', alpha=.2)
    ax.margins(x=.16); fig.tight_layout(); fig.savefig(ROOT / 'latency-trials.png'); plt.close(fig)

profile = ROOT / 'profile-accounting.json'
if profile.exists():
    rows = json.loads(profile.read_text())
    cases = sorted({r['case'] for r in rows}, key=lambda c: (c != 'profile-reference', c))
    if cases:
        keys = ['compute', 'communication', 'dependency_poll', 'block_barrier',
                'completion_signaling', 'queue_load', 'other']
        palette = [colors[4], colors[5], colors[2], colors[3], colors[6], colors[1], colors[0]]
        labels = ['Compute task', 'Communication task', 'Dependency poll', 'Block barrier',
                  'Completion signaling', 'Queue/load', 'Other']
        fig, ax = plt.subplots(figsize=(10, 3.5))
        for y, case in enumerate(cases):
            rr = [r for r in rows if r['case'] == case]; left = 0
            for key, color, label in zip(keys, palette, labels):
                value = st.mean(r['unclassified_ms_per_worker'] if key == 'other'
                                else r['phases_ms_per_worker'].get(key, 0) for r in rr)
                ax.barh(y, value, left=left, color=color, label=label if y == 0 else None)
                if value > 8: ax.text(left + value / 2, y, f'{value:.1f}', ha='center', va='center', fontsize=10)
                left += value
        ax.set(yticks=range(len(cases)),
               yticklabels=['Reference' if c == 'profile-reference' else 'Candidate' for c in cases],
               xlabel='Four-rank mean recorded milliseconds per nominal worker',
               title='Worker phase accounting in instrumented runs')
        ax.invert_yaxis(); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.31), ncol=4, frameon=False, fontsize=9)
        fig.subplots_adjust(left=.13, right=.99, top=.82, bottom=.37)
        fig.savefig(ROOT / 'worker-phase-accounting.png'); plt.close(fig)
        fig, axes = plt.subplots(4, len(cases), figsize=(7 * len(cases), 9), squeeze=False)
        for col, case in enumerate(cases):
            for rank in range(4):
                path = ROOT / 'evidence' / case / f'block-timeline-rank{rank}.npz'
                data = np.load(path); states = data['states']; width = states.shape[1] * int(data['sample_ns']) / 1e6
                ax = axes[rank, col]
                ax.imshow(states, aspect='auto', interpolation='nearest', origin='lower',
                          extent=(0, width, 0, states.shape[0]), vmin=0, vmax=7, cmap=ListedColormap(colors))
                ax.set(ylabel=f'GPU {rank}\nWorker block')
                if rank == 0: ax.set_title('Candidate' if case == 'profile-fast' else 'Reference')
                if rank == 3: ax.set_xlabel('ms from each rank’s first recorded actor')
        fig.legend(handles=[Patch(color=color, label=label) for color, label in zip(colors, names)],
                   loc='lower center', ncol=4, frameon=False, fontsize=9)
        fig.suptitle('Assigned SM profiler: one row per worker block; ranks use separate clocks')
        fig.tight_layout(rect=(0, .07, 1, .97)); fig.savefig(ROOT / 'worker-timelines.png'); plt.close(fig)

zoom = ROOT / 'zoom-ranges.json'
if zoom.exists():
    zooms = json.loads(zoom.read_text())
    fig, axes = plt.subplots(1, len(zooms), figsize=(8 * len(zooms), 7), squeeze=False)
    for col, data in enumerate(zooms):
        ax = axes[0, col]
        for phase in range(1, 8):
            for worker in range(100):
                ranges = [(r['start_us'], r['end_us'] - r['start_us'])
                          for r in data['ranges'] if r['worker'] == worker and r['phase'] == phase]
                if ranges:
                    height = .3 if phase == 7 else .9
                    ax.broken_barh(ranges, (worker + (.9 - height) / 2, height),
                                   facecolors=colors[phase], edgecolors='none')
        ax.set(xlim=(0, data['window_us']), ylim=(0, 100), ylabel='GPU 0 worker block',
               xlabel='Microseconds from this rank’s first recorded actor',
               title='Reference' if data['case'] == 'profile-reference' else 'Candidate')
    fig.suptitle('Exact recorded ranges: first 500 µs (one instrumented invocation per configuration)')
    fig.legend(handles=[Patch(color=colors[i], label=names[i]) for i in range(1, 8)],
               loc='lower center', ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .95)); fig.savefig(ROOT / 'worker-zoom.png'); plt.close(fig)
print('Figures and trial CSV regenerated from available saved evidence.')

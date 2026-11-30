"""Analyze assigned-profiler CSV without mixing overlapping actor lifetimes."""
import csv, json, statistics
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
rows = list(csv.DictReader((root/'assigned.csv').open()))
for r in rows:
    for k in ['sm_id','block_id','warp_group','event_no','event_type','start_ns','end_ns','duration_ns']:
        r[k] = int(r[k])
workers = [r for r in rows if r['event_no']==0]
schedulers = [r for r in rows if r['event_no']==4]
assert len(workers)==96 and len(schedulers)==48
assert len({r['block_id'] for r in workers})==96
origin = min(r['start_ns'] for r in workers+schedulers)
end = max(r['end_ns'] for r in workers+schedulers)
span = end-origin
phases = defaultdict(list)
for r in rows:
    if r['actor']=='worker' and r['event_type']==0 and r['event_no']!=0:
        phases[r['block_id']].append(r)
for block, events in phases.items():
    events.sort(key=lambda r:r['start_ns'])
    assert all(a['end_ns']<=b['start_ns'] for a,b in zip(events,events[1:])), block
sums = Counter()
for r in rows:
    if r['actor']=='worker' and r['event_no']!=0 and r['event_type']==0:
        key = 'compute' if 8<=r['event_no']<=28 else r['name']
        sums[key] += r['duration_ns']
normalized = {k:v/96/1e6 for k,v in sums.items()}
summary = {
    'source':'Unmodified leepoly/sm-profiler; MPK call-site instrumentation',
    'scope':'Qwen3-8B, 1 A100, batch 1; final measured trial trace',
    'events':len(rows), 'compute_events':sum(8<=r['event_no']<=28 for r in rows),
    'worker_blocks':len(workers), 'scheduler_warps':len(schedulers),
    'recorded_actor_span_ms':span/1e6,
    'work_lower_bound_ms':normalized['compute'],
    'gap_ms':span/1e6-normalized['compute'],
    'normalized_worker_phases_ms':normalized,
    'unclassified_ms':span/1e6-sum(normalized.values()),
    'worker_sm_ids':sorted({r['sm_id'] for r in workers}),
    'scheduler_sm_ids':sorted({r['sm_id'] for r in schedulers}),
    'limitations':['Recorded actor span excludes launch/exit outside instrumentation.',
        'Dependency wait includes a block barrier; queue phase includes descriptor loading.',
        'Phase accounting does not establish ready-to-start scheduler latency or causal task skew.',
        'Scheduler preparation is nested in event processing; never sum both.']}
for mode in ['baseline','profiled']:
    data=json.loads((root/(mode+'.json')).read_text())
    times=[t['gpu_elapsed_ms'] for t in data['benchmark_trials'] if t['measured']]
    summary[mode]={'trials_ms':times,'mean_ms':statistics.mean(times),'sample_sd_ms':statistics.stdev(times)}
(root/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
colors={1:'#a9acb1',2:'#e6ab02',3:'#7570b3'}
fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True,gridspec_kw={'height_ratios':[2,1]})
polygons=[[],[]]; facecolors=[[],[]]
for r in rows:
    n=r['event_no']
    if r['actor']=='worker' and n in [1,2,3,*range(8,29)]:
        x=(r['start_ns']-origin)/1e6; e=(r['end_ns']-origin)/1e6; y=r['block_id']
        polygons[0].append([(x,y-.45),(e,y-.45),(e,y+.45),(x,y+.45)])
        facecolors[0].append('#1b9e77' if n>=8 else colors[n])
    elif r['actor']=='scheduler' and n in [5,6]:
        y=r['block_id']*4+r['warp_group']
        x=(r['start_ns']-origin)/1e6; e=(r['end_ns']-origin)/1e6
        polygons[1].append([(x,y-.45),(e,y-.45),(e,y+.45),(x,y+.45)])
        facecolors[1].append('#377eb8' if n==6 else '#dddddd')
for i,ax in enumerate(axes):
    ax.add_collection(PolyCollection(polygons[i],facecolors=facecolors[i],edgecolors='none'))
    ax.set_xlim(0,span/1e6);ax.set_ylim(-1,96 if i==0 else 48)
axes[0].set_ylabel('Worker block'); axes[1].set_ylabel('Scheduler warp\n(block × 4 + warp)')
axes[1].set_xlabel('Time from first recorded actor start (ms)')
axes[0].set_title('Assigned SM profiler: MPK worker and scheduler timelines\nGreen: compute · Yellow: dependency wait + barrier · Gray: queue/load · Purple: signaling')
axes[1].set_title('Blue: event processing · Gray: waiting for queue events')
fig.tight_layout();fig.savefig(root/'assigned-timeline.png',dpi=180);plt.close(fig)

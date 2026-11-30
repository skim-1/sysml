"""Identity-control comparison. Processes, not repeated invocations, are units."""
from pathlib import Path
import json,statistics as st,sys
import numpy as np

p=Path(sys.argv[1]);lat=json.loads((p/'latency-summary.json').read_text());by={r['case']:r for r in lat}
order='reference sync state split unified unified split state sync reference state reference unified sync split'.split()
arms={};blocks=[{} for _ in range(3)]
for i,kind in enumerate(order,1):
    name=f'repeat-{i}-{kind}';assert name in by,name
    value=by[name]['median_max_rank_ms'];blocks[(i-1)//5][kind]=value
for kind in ['reference','sync','state','split','unified']:
    values=[b[kind] for b in blocks]
    arms[kind]=dict(process_medians_ms=values,median_process_ms=st.median(values),
                    mean_process_ms=st.mean(values),range_ms=[min(values),max(values)])
comparisons=[]
for kind in ['sync','state','split','unified']:
    delta=[b[kind]-b['reference'] for b in blocks];mean=st.mean(delta)
    half=4.302652729911275*st.stdev(delta)/(3**.5)
    comparisons.append(dict(control=kind,paired_slowdown_ms=delta,mean_paired_slowdown_ms=mean,
                            descriptive_95pct_t_interval_ms=[mean-half,mean+half],
                            caution='Three fresh process blocks only; four comparisons, no multiplicity correction'))
profiles=[]
for folder in sorted(p.iterdir()):
    if not folder.is_dir() or not(folder/'output.json').exists():continue
    if not folder.name.startswith(('profile-','osprofile-')):continue
    rows=[json.loads((folder/f'rank{r}.trials.json').read_text())['trials'] for r in range(4)]
    measured=[i for i,x in enumerate(rows[0]) if x['measured']]
    assert len(measured)==1
    profiles.append(dict(case=folder.name,max_rank_ms=max(rows[r][measured[0]]['gpu_elapsed_ms'] for r in range(4)),
                         warmups=sum(not t['measured'] for t in rows[0])))
owners=[]
for r in range(4):
    paths=[p/n/f'task-timings-rank{r}.npz' for n in ['profile-reference','profile-unified']]
    if all(f.exists() for f in paths):
        with np.load(paths[0]) as a,np.load(paths[1]) as b:
            assert a['owners'].shape==b['owners'].shape==(17,29948)
            equal=bool(np.array_equal(a['owners'],b['owners']));assert equal
            owners.append(dict(rank=r,passes=17,workers_by_task_identical=True))
out=dict(arms=arms,paired_blocks=blocks,comparisons=comparisons,instrumentation_scopes=profiles,
         full_trace_worker_ownership_checks=owners,
         limits=['Only three fresh processes per arm; screen/anchor excluded from paired comparison.',
                 'Numerical checks establish agreement with FIFO, not an independent full-model reference.',
                 'Static stack and instruction counts are compiled allocations, not measured executed spill cost.',
                 'Zero-lending controls preserve FIFO control routing and worker ownership. Active lending also changes resource count/assignment; subtracting timings does not isolate one cause.',
                 'Full and scheduler-only tracing change code and runtime; one instrumented invocation per scope, not a speedup measurement.'])
(p/'identity-summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(arms=arms,comparisons=comparisons,owners=owners),indent=2))

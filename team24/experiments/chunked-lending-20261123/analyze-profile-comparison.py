"""Compare matched early sends and task types from validated FIFO replay caches.
Run after analyze-wait-causes.py has mapped each assigned-profiler trace.
"""
from pathlib import Path
from collections import defaultdict
import json,sys
import numpy as np

root=Path(sys.argv[1]);names=[x for x in ['profile-reference','profile-whole','profile-fast'] if(root/x/'output.json').exists()]
assert 'profile-fast' in names and 'profile-whole' in names
summary=[];witnesses=[];by_type=[]
quantiles=lambda values:[float(x) for x in np.quantile(values,[.5,.95,1])]
for rank in range(4):
    data={}
    for name in names:
        p=root/name
        graph=json.loads((p/'compiled'/f'task_graph_rank{rank}.json').read_text())
        with np.load(p/f'task-timings-rank{rank}.npz') as saved:
            data[name]=(graph,saved['timing'],saved['owners'])
    graph,timing,owners=data['profile-fast']
    assert timing.shape[1]==17
    assert all(g==graph for g,t,o in data.values())
    producers=defaultdict(list)
    for tid,t in enumerate(graph['all_tasks']):producers[t['trigger_event']].append(tid)
    for epoch in range(17):
        for worker in range(100,104):
            ids=np.flatnonzero(owners[epoch]==worker);tid=int(ids[np.argmin(timing[0,epoch,ids])])
            task=graph['all_tasks'][tid];assert task['task_type']==301
            dep=task['dependent_event'];group=producers[dep]
            assert group and all(i>=2 for i in group) and not(dep&0x1e00000000000000)
            row=dict(rank=rank,epoch=epoch+1,worker=worker,task_id=tid,local_producer_ids=group)
            for name,(g,t,o) in data.items():
                ready=int(t[5,epoch,group].max());poll=int(t[2,epoch,tid]);start=int(t[0,epoch,tid])
                assert start>=ready
                row[name]=dict(ready_to_compute_us=(start-ready)/1000,
                               ready_to_poll_us=max(0,poll-ready)/1000,
                               poll_begins_before_confirmed_ready=poll<ready)
            witnesses.append(row)
    kinds=np.array([x['task_type'] for x in graph['all_tasks']])
    for name,(g,t,o) in data.items():
        for kind in sorted(set(kinds[2:])):
            a=t[6][:,np.flatnonzero(kinds==kind)]
            by_type.append(dict(case=name,rank=rank,task_type=int(kind),timed_tasks=int(a.size),
                                aggregate_task_ms=int(a.sum())/1e6,
                                duration_us_p50_p95_max=quantiles(a.ravel()/1000)))
assert len(witnesses)==272
for name in names:
    summary.append(dict(case=name,matched_first_sends=272,
        ready_to_compute_us_p50_p95_max=quantiles([r[name]['ready_to_compute_us'] for r in witnesses]),
        ready_to_poll_us_p50_p95_max=quantiles([r[name]['ready_to_poll_us'] for r in witnesses]),
        polls_begun_before_confirmed_ready=sum(r[name]['poll_begins_before_confirmed_ready'] for r in witnesses)))
comparisons=[]
for kind in sorted({r['task_type'] for r in by_type}):
    values={name:sum(r['aggregate_task_ms'] for r in by_type if r['task_type']==kind and r['case']==name)/4 for name in names}
    comparisons.append(dict(task_type=kind,mean_rank_aggregate_task_ms=values,
        chunks_percent_change_vs_whole=100*(values['profile-fast']/values['profile-whole']-1),
        chunks_percent_change_vs_fifo=None if 'profile-reference' not in names else 100*(values['profile-fast']/values['profile-reference']-1)))
result=dict(startup_summary=summary,startup_witnesses=witnesses,per_rank_task_types=by_type,task_duration_comparison=comparisons,
    limits=['One instrumented invocation per arm. First borrowed sends are selected from the chunked run and matched by task IDs in the other runs.',
            'Task IDs are reconstructed from the unchanged deterministic FIFO queues; they are not directly recorded in the profiler event field.',
            'Confirmed readiness uses all local producer signaling ends. Ready-to-start includes runtime and instrumentation.',
            'Concurrent intervals cannot be added into a serial saving. A shorter early-send delay need not shorten total runtime.',
            'Task-duration sums are worker-time observations, not elapsed latency or isolated arithmetic costs.'])
(root/'profile-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(summary,indent=2))

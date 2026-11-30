"""Match task identities through the selected host descriptor permutation."""
from pathlib import Path
from collections import defaultdict
import json,sys,numpy as np
p=Path(sys.argv[1]);rows=[]
def summary(a):return [float(x) for x in np.quantile(a,[.5,.95,1])]
for r in range(4):
    paths=[p/x/f'task-timings-rank{r}.npz' for x in ['profile-reference','profile-candidate']]
    assert all(x.exists() for x in paths)
    manifest=json.loads((p/'profile-candidate/compiled/compiled-schedule.json').read_text())
    mapping=np.asarray(manifest['ranks'][r]['new_slot_to_original_task']);inverse=np.argsort(mapping)
    g=json.loads((p/'profile-reference/compiled'/f'task_graph_rank{r}.json').read_text())
    candidate=json.loads((p/'profile-candidate/compiled'/f'task_graph_rank{r}.json').read_text())
    assert candidate['all_tasks']==[g['all_tasks'][t] for t in mapping]
    with np.load(paths[0]) as a,np.load(paths[1]) as b:
        assert a['timing'].shape==b['timing'].shape==(7,17,len(mapping))
        assert np.array_equal(a['owners'],b['owners'])
        ta=a['timing'];tb=b['timing'][:,:,inverse];oa=a['owners'];ob=b['owners'][:,inverse]
        types=np.array([t['task_type'] for t in g['all_tasks']])
        durations=[]
        for kind in sorted(set(types[2:])):
            ids=np.flatnonzero(types==kind);av=ta[6,:,ids].ravel();bv=tb[6,:,ids].ravel()
            durations.append(dict(task_type=int(kind),reference_task_time_sum_ms=int(av.sum())/1e6,
                                   candidate_task_time_sum_ms=int(bv.sum())/1e6,
                                   reference_duration_us_p50_p95_max=summary(av/1000),
                                   candidate_duration_us_p50_p95_max=summary(bv/1000)))
        producers=defaultdict(list)
        for tid,t in enumerate(g['all_tasks'][1:],1):producers[t['trigger_event']].append(tid)
        readiness=[]
        for name,timing in [('reference',ta),('candidate',tb)]:
            delay=[];upper_delay=[];before_poll=total=uncertain_starts=0
            for tid,t in enumerate(g['all_tasks'][2:],2):
                dep=t['dependent_event']
                if dep==0x7ffffffffffffffe or dep&0x1e00000000000000:continue
                group=producers[dep]
                if any(i<2 for i in group):continue
                lo=timing[4,:,group].max(axis=0);ready=timing[5,:,group].max(axis=0);start=timing[0,:,tid]
                assert (start>=lo).all()
                delay.extend(np.maximum(0,start-ready)/1000);upper_delay.extend(np.maximum(0,start-lo)/1000)
                before_poll+=int((ready<=timing[2,:,tid]).sum());total+=17;uncertain_starts+=int((start<ready).sum())
            readiness.append(dict(case=name,local_tasks=total,ready_to_execution_lower_bound_us_p50_p95_max=summary(delay),
                                  ready_to_execution_upper_bound_us_p50_p95_max=summary(upper_delay),
                                  starts_inside_release_marker_uncertainty=uncertain_starts,
                                  confirmed_ready_before_own_poll=before_poll))
        rows.append(dict(rank=r,passes=17,same_workers_by_dispatch_slot=True,
                         different_workers_by_original_task=int((oa[:,2:]!=ob[:,2:]).sum()),
                         duration_comparison=durations,local_readiness_comparison=readiness))
(p/'semantic-profile-comparison.json').write_text(json.dumps(dict(ranks=rows,limits=[
    'One instrumented invocation per case. Task IDs are reconstructed using the actual saved descriptor graph and deterministic queue order.',
    'Only local dependency readiness is compared; remote clocks are not aligned.',
    'Ready-to-execution includes queueing, dependency checks, barriers and tracing; concurrent delays cannot be added as serial savings.',
    'Task timer ranges are observed execution, not pure arithmetic costs or uninstrumented slowdown attribution.']),indent=2)+'\n')
print('PASS: full17 semantic task match, descriptor permutations and unchanged FIFO slot ownership on four ranks')

"""Profile-guided queue placement; fixed task graph, FIFO workers, equal quotas.

Searches simulated queue bounds, not achieved GPU latency. The two measured
duration sets are used as a robustness screen; later GPU trials are independent.
"""
from pathlib import Path
from collections import Counter
import ast
import bisect
import hashlib
import json
import random
import sys
import numpy as np

root = Path(sys.argv[1]); output = Path(sys.argv[2]); output.mkdir(exist_ok=True)
source = root / 'analyze-wait-causes.py'
functions = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)
             and n.name in ('event_key', 'dependency_bound')]
INVALID = 0x7ffffffffffffffe; TAG = 0x1e00000000000000
ns = dict(Counter=Counter, np=np, INVALID=INVALID, TAG=TAG)
exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), ns)
bound = ns['dependency_bound']; event_key = ns['event_key']
W = 100; rng = random.Random(20261123)
graphs = [json.loads((root / 'profile-reference/compiled' / f'task_graph_rank{r}.json').read_text()) for r in range(4)]
N = len(graphs[0]['all_tasks']); quotas = np.array([len(range(2+r, N, W)) for r in range(W)])
end_residue = (N-3) % W
weights = {}; base_owners = []; auxiliary = []; median = []
for case in ['profile-reference', 'profile-fast']:
    timings = []
    for rank in range(4):
        graph = json.loads((root / case / 'compiled' / f'task_graph_rank{rank}.json').read_text())
        assert graph == graphs[rank]
        with np.load(root / case / f'task-timings-rank{rank}.npz', allow_pickle=False) as saved:
            timings.append(saved['timing'])
            if case == 'profile-reference': base_owners.append(saved['owners'])
    weights[case] = timings
for rank, graph in enumerate(graphs):
    writers = {}; aux = {}
    for tid, task in enumerate(graph['all_tasks'][1:], 1):
        if task['task_type'] == 107:
            x = task['inputs'][0]; aux[tid] = writers[x['base_ptr'], x['offset']]
        if task['task_type'] != 301:
            for x in task['outputs'] or []: writers[x['base_ptr'], x['offset']] = task['trigger_event']
    auxiliary.append(aux)
    median.append(np.median(weights['profile-reference'][rank][6], axis=0).astype(np.int64))

def validate(maps):
    for mapping in maps:
        assert mapping[:2] == [0, 1] and mapping[-1] == N-1
        assert sorted(mapping) == list(range(N))
        for worker in range(W):
            queue = mapping[2+worker::W]
            assert queue == sorted(queue) and len(queue) == quotas[worker]

def remap(maps, owners):
    result = []
    for mapping, old in zip(maps, owners):
        new = np.full_like(old, -1)
        new[:, np.asarray(mapping[2:])] = old[:, 2:]
        result.append(new)
    return result

one_pass_weights = {}
for case, timings in weights.items():
    one_pass_weights[case] = []
    for t in timings:
        a = np.zeros((7, 1, N), np.int64); a[6, 0] = np.median(t[6], axis=0).astype(np.int64)
        one_pass_weights[case].append(a)
one_pass_owners = [x[:1] for x in base_owners]
identity = [list(range(N)) for _ in range(4)]
baseline = {case: bound(graphs, t, one_pass_owners, auxiliary, W, queued=True)[0][0]
            for case, t in one_pass_weights.items()}

def score(maps):
    validate(maps); owners = remap(maps, one_pass_owners); scores = {}
    for case, t in one_pass_weights.items():
        scores[case] = int(bound(graphs, t, owners, auxiliary, W, queued=True)[0][0])
    ratios=[scores[c]/baseline[c] for c in scores]
    return (max(ratios),sum(ratios)/len(ratios)), scores

def greedy(count_weight, tie_mode):
    available = np.zeros((4, W)); assigned = np.zeros((4, W), np.int32)
    remaining = np.tile(quotas, (4, 1)); remaining[:, end_residue] -= 1
    queues = [[[] for _ in range(W)] for _ in range(4)]
    ready = {}; seen = Counter(); maxima = {}
    for rank, graph in enumerate(graphs): ready[event_key(graph['all_tasks'][1]['trigger_event'])] = 0.
    avg = [float(d[2:].mean()) for d in median]
    for tid in range(2, N):
        for rank, graph in enumerate(graphs):
            task = graph['all_tasks'][tid]; when = 0.
            if task['dependent_event'] != INVALID: when = max(when, ready[event_key(task['dependent_event'])])
            if tid in auxiliary[rank]: when = max(when, ready[event_key(auxiliary[rank][tid])])
            if tid == N-1:
                worker = end_residue
            else:
                cost = np.maximum(available[rank], when) + count_weight * avg[rank] * assigned[rank]
                cost[remaining[rank] == 0] = np.inf
                tied = np.flatnonzero(cost == cost.min())
                if tie_mode == 'best_fit': worker = int(tied[np.argmax(available[rank, tied])])
                elif tie_mode == 'original' and (tid-2) % W in tied: worker = (tid-2) % W
                else: worker = int(tied[np.argmin(available[rank, tied])])
                remaining[rank, worker] -= 1
            queues[rank][worker].append(tid); assigned[rank, worker] += 1
            end = max(float(available[rank, worker]), when) + int(median[rank][tid])
            available[rank, worker] = end
            key = event_key(task['trigger_event']); seen[key] += 1
            maxima[key] = max(maxima.get(key, 0.), end)
            target, index, _ = key
            if seen[key] == graphs[target]['all_events'][index]['num_triggers']: ready[key] = maxima[key]
    maps = []
    for rank in range(4):
        mapping = list(range(N))
        for worker in range(W):
            assert len(queues[rank][worker]) == quotas[worker]
            mapping[2+worker::W] = queues[rank][worker]
        maps.append(mapping)
    validate(maps); return maps

def greedy_wave(tie_mode):
    available=np.zeros((4,W));used=np.zeros((4,W),bool)
    queues=[[[] for _ in range(W)] for _ in range(4)]
    ready={event_key(g['all_tasks'][1]['trigger_event']):0. for g in graphs}
    seen=Counter();maxima={};old_wave=-1
    for tid in range(2,N):
        wave=(tid-2)//W
        if wave!=old_wave:used[:]=False;old_wave=wave
        allowed=min(W,N-(2+wave*W))
        for rank,graph in enumerate(graphs):
            task=graph['all_tasks'][tid];when=0.
            if task['dependent_event']!=INVALID:when=max(when,ready[event_key(task['dependent_event'])])
            if tid in auxiliary[rank]:when=max(when,ready[event_key(auxiliary[rank][tid])])
            cost=np.maximum(available[rank],when);cost[used[rank]]=np.inf;cost[allowed:]=np.inf
            if wave==(N-3)//W and tid!=N-1:cost[end_residue]=np.inf
            if tid==N-1:worker=end_residue
            else:
                tied=np.flatnonzero(cost==cost.min())
                if tie_mode=='best_fit':worker=int(tied[np.argmax(available[rank,tied])])
                elif tie_mode=='original' and (tid-2)%W in tied:worker=(tid-2)%W
                else:worker=int(tied[np.argmin(available[rank,tied])])
            assert not used[rank,worker];used[rank,worker]=True;queues[rank][worker].append(tid)
            end=max(float(available[rank,worker]),when)+int(median[rank][tid]);available[rank,worker]=end
            key=event_key(task['trigger_event']);seen[key]+=1;maxima[key]=max(maxima.get(key,0.),end)
            target,index,_=key
            if seen[key]==graphs[target]['all_events'][index]['num_triggers']:ready[key]=maxima[key]
    maps=[]
    for rank in range(4):
        mapping=list(range(N))
        for worker in range(W):mapping[2+worker::W]=queues[rank][worker]
        maps.append(mapping)
    validate(maps);return maps

history=[];best_maps=identity;best_score=(1.,1.);best_name='identity';best_values=baseline
for mode in ['best_fit','original','least_loaded']:
    maps=greedy_wave(mode);value,values=score(maps)
    record=dict(candidate='wave-'+mode,normalized_worst_and_mean_bound=value,one_pass_bounds_ns=values)
    history.append(record);print(json.dumps(record),flush=True)
    if value<best_score:best_maps,best_score,best_name,best_values=maps,value,record['candidate'],values

# Local search swaps tasks between queue residues, preserving quotas and each
# queue's original task-ID order. No new data/FIFO cycle can be introduced.
producer_groups={}
for rank,g in enumerate(graphs):
    for tid,t in enumerate(g['all_tasks'][2:],2):producer_groups.setdefault(event_key(t['trigger_event']),[]).append((rank,tid))
for step in range(48):
    timing=one_pass_weights['profile-reference'];owner=remap(best_maps,one_pass_owners)
    peak,pred,finish,cause=bound(graphs,timing,owner,auxiliary,W,queued=True)
    nodes=[];node=peak[1]
    while node>=0:
        rank,offset=divmod(node,N-2);tid=offset+2
        if cause[node]==3 and tid!=N-1:
            t=graphs[rank]['all_tasks'][tid];deps=[]
            if t['dependent_event']!=INVALID:deps.append(event_key(t['dependent_event']))
            if tid in auxiliary[rank]:deps.append(event_key(auxiliary[rank][tid]))
            ready=max([int(finish[r*(N-2)+i-2]) for d in deps for r,i in producer_groups[d] if i>=2] or [0])
            delay=int(finish[int(pred[node])])-ready
            nodes.append((delay,rank,tid))
        node=int(pred[node])
    if not nodes:break
    nodes.sort(reverse=True);_,rank,tid=nodes[step%min(16,len(nodes))]
    inverse=np.argsort(np.asarray(best_maps[rank]));residue=(int(inverse[tid])-2)%W
    options=[]
    for r in range(W):
        if r==residue:continue
        queue=best_maps[rank][2+r::W];at=bisect.bisect_left(queue,tid)
        before=0 if at==0 else int(finish[rank*(N-2)+queue[at-1]-2])
        candidates=queue[max(0,at-1):min(len(queue),at+1)]
        for other in candidates:
            if other!=N-1:options.append((before,abs(other-tid),r,other))
    options.sort();pick=(step//16)%min(4,len(options));_,_,other_residue,other=options[pick]
    maps=[x.copy() for x in best_maps]
    for r,remove,insert in [(residue,tid,other),(other_residue,other,tid)]:
        queue=maps[rank][2+r::W];queue.remove(remove);bisect.insort(queue,insert);maps[rank][2+r::W]=queue
    value, values = score(maps)
    accepted = value < best_score
    history.append(dict(candidate=f'swap-{step}', rank=rank, tasks=[tid, other], accepted=accepted,
                        normalized_worst_and_mean_bound=value, one_pass_bounds_ns=values))
    if accepted:
        best_maps, best_score, best_name, best_values = maps, value, f'swap-{step}', values
        print('ACCEPT', step, best_score, flush=True)

validate(best_maps)
full = {}
for case, t in weights.items():
    original = bound(graphs, t, base_owners, auxiliary, W, queued=True)[0][0]
    candidate = bound(graphs, t, remap(best_maps, base_owners), auxiliary, W, queued=True)[0][0]
    full[case] = dict(reference_queue_bound_ms=original/1e6, candidate_queue_bound_ms=candidate/1e6,
                      bound_reduction_ms=(original-candidate)/1e6)
    print('FULL_REPLAY', case, full[case], flush=True)
ranks = []
for rank, graph in enumerate(graphs):
    fingerprint = hashlib.sha256(json.dumps(graph,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ranks.append(dict(graph_sha256=fingerprint, duration_ns=median[rank].tolist(), dispatch_order=best_maps[rank]))
plan = dict(world_size=4, workers=W, scheduler_blocks=8, ranks=ranks,
            training=dict(source=str(root), cases=list(weights), aggregation='Per-task median across 17 instrumented passes; no GPU speedup predicted'),
            planner='duration-aware quota-constrained placement plus critical-FIFO-edge swap hill climb',
            seed=20261123, selected=best_name, full_profile_bound_replays=full,
            invariants=dict(exact_once=True, original_ids_and_events=True, fixed_queue_quotas=True,
                            control_positions_unchanged=True, every_worker_queue_ascending_task_ids=True),
            limit='Simulation of fixed measured task durations. Unmeasured signaling/transport costs are zero. Must evaluate numerical correctness and uninstrumented GPU latency before claiming a benefit.')
(output/'placement-plan.json').write_text(json.dumps(plan,separators=(',',':'))+'\n')
(output/'search-history.json').write_text(json.dumps(dict(baseline_one_pass_ns=baseline,search=history,selected=best_name,full_profile_replays=full),indent=2)+'\n')
print('SELECTED', best_name, 'worst normalized bound', best_score, flush=True)

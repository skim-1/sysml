"""Host-only, dependency-valid queue ordering for the offline MPK experiment.

Task IDs, descriptors, events and worker assignment are unchanged. The GPU
reads one precomputed task ID per dispatch slot; workers retain FIFO execution.
"""
import hashlib
import heapq
import json
from collections import defaultdict

INVALID = 0x7ffffffffffffffe
POLICIES = ('static_control', 'static_critical')


def graph_fingerprint(graph):
    return hashlib.sha256(json.dumps(graph, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def compact_graph(graph, weights):
    tasks = graph['all_tasks']
    if len(weights) != len(tasks) or any(int(w) < 0 for w in weights):
        raise ValueError('one nonnegative duration is required per task')
    launch = [e for e in graph['all_events'] if e['event_type'] == 903]
    if len(launch) != 1 or (launch[0]['first_task_id'], launch[0]['last_task_id']) != (2, len(tasks)):
        raise ValueError('static ordering supports one whole-graph launch range [2, N)')
    if [t['task_type'] for t in tasks[:2]] != [0, 10]:
        raise ValueError('unexpected graph-control descriptors')
    return {'tasks': [(t['dependent_event'], t['trigger_event'], int(weights[i]))
                      for i, t in enumerate(tasks)],
            'triggers': [e['num_triggers'] for e in graph['all_events']],
            'types': [t['task_type'] for t in tasks]}


def build_orders(graphs, workers, priority=True, communication_guard="none"):
    """Global weighted bottom-level Kahn order, projected onto fixed workers.

    Event nodes avoid expanding many-to-many producer-consumer edges. Remote
    event IDs are retained exactly. Zero-cost event nodes connect the GPUs.
    """
    if workers < 1 or not graphs:
        raise ValueError('positive worker count and nonempty graph set required')
    sizes = [len(g['tasks']) for g in graphs]
    if len(set(sizes)) != 1:
        raise ValueError('this experiment requires equal-sized rank graphs')
    n = sizes[0]; ranks = len(graphs); count = n*ranks
    event_nodes = {}; produced = defaultdict(int)
    def event_node(e):
        if e not in event_nodes: event_nodes[e] = count + len(event_nodes)
        return event_nodes[e]
    pairs = []; costs = [0]*count
    for r,g in enumerate(graphs):
        for t,(dep,sig,w) in enumerate(g['tasks'][2:],2):
            node = r*n+t; costs[node] = w
            pairs.append((node, event_node(sig))); produced[sig] += 1
            if dep != INVALID: pairs.append((event_node(dep),node))
    for e in event_nodes:
        owner = (e >> 32) & 0xffff; index = e & 0xffffffff
        if owner >= ranks or index >= len(graphs[owner]['triggers']):
            raise ValueError('event outside supplied rank graphs')
        expected = graphs[owner]['triggers'][index]
        if produced[e] != expected:
            raise ValueError(f'event {e}: {produced[e]} producers, expected {expected}')
    if communication_guard not in ("none", "subsequence", "anchors"):
        raise ValueError("unknown communication guard")
    guard_edges = []
    if communication_guard != "none":
        for r, g in enumerate(graphs):
            if len(g.get("types", [])) != n:
                raise ValueError("communication guard requires task types")
            for worker in range(workers):
                previous_anchor = None
                segment = []
                for t in range(2 + worker, n, workers):
                    dep = g["tasks"][t][0]
                    anchor = g["types"][t] in (107, 301) or (dep != INVALID and bool(dep & 0x1e00000000000000))
                    if anchor:
                        if previous_anchor is not None:
                            guard_edges.append((r*n+previous_anchor, r*n+t))
                        if communication_guard == "anchors":
                            guard_edges.extend((r*n+x, r*n+t) for x in segment)
                        previous_anchor = t
                        segment = []
                    else:
                        if communication_guard == "anchors" and previous_anchor is not None:
                            guard_edges.append((r*n+previous_anchor, r*n+t))
                        segment.append(t)
    pairs.extend(guard_edges)
    size = count+len(event_nodes); costs += [0]*len(event_nodes)
    edges = [[] for _ in range(size)]; indegree = [0]*size
    active = set(event_nodes.values())
    for r in range(ranks): active.update(range(r*n+2,(r+1)*n))
    for a,b in pairs: edges[a].append(b); indegree[b] += 1
    degree = indegree.copy(); heap = [v for v in active if degree[v] == 0]; heapq.heapify(heap); topo = []
    while heap:
        v=heapq.heappop(heap); topo.append(v)
        for child in edges[v]:
            degree[child]-=1
            if degree[child]==0:heapq.heappush(heap,child)
    if len(topo)!=len(active):raise ValueError('dependency graph has a cycle')
    bottom = [0]*size
    for v in reversed(topo):bottom[v]=costs[v]+max((bottom[c] for c in edges[v]),default=0)
    degree=indegree.copy(); ready=[(-bottom[v],v % n if v<count else -1,v) for v in active if degree[v]==0];heapq.heapify(ready);ordered=[]
    while ready:
        _,_,v=heapq.heappop(ready);ordered.append(v)
        for child in edges[v]:
            degree[child]-=1
            if degree[child]==0:heapq.heappush(ready,(-bottom[child],child % n if child<count else -1,child))
    position={v:i for i,v in enumerate(ordered)}
    assert all(position[a]<position[b] for a,b in pairs)
    per_worker=[[[] for _ in range(workers)] for _ in graphs]
    for v in ordered:
        if v<count:
            r,t=divmod(v,n);per_worker[r][(t-2)%workers].append(t)
    maps=[];changed=[]
    for r in range(ranks):
        mapping=list(range(n))
        for worker,ids in enumerate(per_worker[r]):
            slots=list(range(2+worker,n,workers))
            if priority:
                for slot,t in zip(slots,ids):mapping[slot]=t
        if sorted(mapping)!=list(range(n)):raise AssertionError('not an exactly-once permutation')
        if any((slot-2)%workers!=(t-2)%workers for slot,t in enumerate(mapping[2:],2)):
            raise AssertionError('worker assignment changed')
        # Every per-worker edge is forward in the same global dependency-valid
        # order, so adding these FIFO edges cannot create a dependency cycle.
        if priority:
            for worker in range(workers):
                q=[mapping[s] for s in range(2+worker,n,workers)]
                assert all(position[r*n+a]<position[r*n+b] for a,b in zip(q,q[1:]))
        maps.append(mapping);changed.append(sum(i!=t for i,t in enumerate(mapping)))
    return maps, {'policy':'static_critical' if priority else 'static_control',
                  'ranks':ranks,'workers':workers,'tasks_per_rank':n,
                  'changed_slots_per_rank':changed,'graph_tasks':ranks*(n-2),
                  'event_nodes':len(event_nodes),'dependency_edges':len(pairs),
                  'weighted_chain_bound_ns':max(bottom),
                  'communication_guard':communication_guard,'communication_guard_edges':len(guard_edges),
                  'exactly_once':True,'same_worker_residue':True,
                  'dependency_and_fifo_union_acyclic':True if priority else None}


def prepare_dispatch_code(graph, rank, world_size, workers, policy, weight_path):
    if policy not in POLICIES:raise ValueError(policy)
    with open(weight_path) as f:profile=json.load(f)
    if profile['world_size']!=world_size or profile['workers']!=workers:
        raise ValueError('priority training profile resource mismatch')
    record=profile['ranks'][rank]
    if graph_fingerprint(graph)!=record['graph_sha256']:
        raise ValueError('task graph does not match priority training profile')
    local=compact_graph(graph,record['duration_ns'])
    if world_size>1:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
        if comm.Get_size()!=world_size or comm.Get_rank()!=rank:
            raise ValueError('priority planner requires matching MPI world')
        graphs=comm.allgather(local)
    else:graphs=[local]
    maps,audit=build_orders(graphs,workers,priority=policy=='static_critical')
    mapping=maps[rank]
    audit.update(rank=rank,profile_sha256=hashlib.sha256(open(weight_path,'rb').read()).hexdigest(),
                 graph_sha256=record['graph_sha256'],training=profile['training'])
    # Declared before persistent_kernel.cuh, hence visible to its scheduler.
    code='#define MPK_STATIC_DISPATCH_ORDER 1\n'
    code+='__device__ unsigned int const mpk_static_dispatch_order[] = {'+','.join(map(str,mapping))+'};\n'
    return code,audit,mapping

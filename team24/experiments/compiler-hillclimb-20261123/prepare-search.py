"""Freeze a stage-local compiler schedule search from measured task durations.

No GPU clock alignment is assumed. Bounds include data, local-reduction, and
FIFO edges, but relax dispatch, signaling and transport costs to zero.
"""
from pathlib import Path
from collections import Counter, defaultdict
import ast
import hashlib
import itertools
import json
import struct
import sys
import numpy as np

BASE = Path(__file__).resolve().parent
COMM = '--communication' in sys.argv
REDUCE = '--reductions' in sys.argv
OUT = BASE / 'reductions' if REDUCE else BASE / 'communication' if COMM else BASE
OUT.mkdir(exist_ok=True)
INPUT = BASE / 'inputs'
CASES = ['worker-capacity-20261122-20', 'dynamic-unified-20261123-24',
         'chunked-lending-20261123-25']
GRAPHS = INPUT / CASES[0] / 'profile-reference/compiled'
graphs = [json.loads((GRAPHS / f'task_graph_rank{r}.json').read_text()) for r in range(4)]
N = len(graphs[0]['all_tasks']); W = 100
INVALID = 0x7ffffffffffffffe; TAG = 0x1e00000000000000

def key(e):
    return ((e >> 32) & 65535, e & 0xffffffff, bool(e & TAG))

events = {}; producers = defaultdict(list); auxiliary = []
for r, g in enumerate(graphs):
    writers = {}; aux = {}
    for tid, t in enumerate(g['all_tasks'][1:], 1):
        if t['task_type'] == 107:
            x = t['inputs'][0]; aux[tid] = writers[x['base_ptr'], x['offset']]
        if t['task_type'] != 301:
            for x in t['outputs'] or []: writers[x['base_ptr'], x['offset']] = t['trigger_event']
        for e in (t['dependent_event'], t['trigger_event']):
            if e != INVALID: events.setdefault(key(e), len(events))
        if t['trigger_event'] != INVALID: producers[key(t['trigger_event'])].append((r, tid))
    auxiliary.append(aux)
needed = np.zeros(len(events), np.int32)
for e, idx in events.items():
    needed[idx] = graphs[e[0]]['all_events'][e[1]]['num_triggers']
    assert len(producers[e]) == needed[idx], (e, len(producers[e]), needed[idx])
tasks = np.full((4, N, 3), -1, np.int32)
roots = []; ends = []
for r, g in enumerate(graphs):
    roots.append(events[key(g['all_tasks'][1]['trigger_event'])])
    ends.append(events[key(g['all_tasks'][-1]['trigger_event'])])
    for tid, t in enumerate(g['all_tasks']):
        for j, e in enumerate((t['dependent_event'], auxiliary[r].get(tid, INVALID), t['trigger_event'])):
            if e != INVALID: tasks[r, tid, j] = events[key(e)]

# Only independent math tiles from one contiguous operator are permutable.
# Communication, reduction, attention, embedding and terminal tasks are pinned.
MATH = {108, 118, 119, 120} | ({301} if COMM or REDUCE else set()) | ({107} if REDUCE else set())
def signature(t):
    return (t['task_type'], tuple(x['base_ptr'] for x in t['inputs'] or []),
            tuple(x['base_ptr'] for x in t['outputs'] or []))

def intervals(x):
    # Offsets are BYTES; strides are ELEMENTS. Only supported dense last axes.
    sizes = {941: 2, 965: 8}
    b = sizes[x['data_type']]
    dims = x['dims']; strides = x['strides']
    assert dims[-1] > 0 and strides[-1] == 1
    rows = itertools.product(*(range(d) for d in dims[:-1]))
    for row in rows:
        start = x['offset'] + b * sum(i*s for i, s in zip(row, strides))
        yield start, start + b*dims[-1]

stages = []; safety = []
for r, g in enumerate(graphs):
    ts = g['all_tasks']; lo = 2
    while lo < N-1:
        hi = lo + 1
        if ts[lo]['task_type'] in MATH:
            while hi < N-1 and signature(ts[hi]) == signature(ts[lo]): hi += 1
        if hi-lo > 1 and ts[lo]['task_type'] in MATH:
            # Every data producer is from an EARLIER global stage, on any rank.
            deps = []
            for tid in range(lo, hi):
                t = ts[tid]
                for e in (t['dependent_event'], auxiliary[r].get(tid, INVALID)):
                    if e != INVALID: deps.extend(producers[key(e)])
            assert all(i < lo for _, i in deps), (r, lo, hi, 'intra-stage dependency')
            # Outputs of separate tiles must be disjoint. Output/input sharing
            # between tiles would require a new WAR/RAW argument, so reject it.
            writes = defaultdict(list); reads = defaultdict(list)
            for tid in range(lo, hi):
                destination = key(ts[tid]['trigger_event'])[0] if ts[tid]['task_type']==301 else r
                for x in ts[tid]['outputs'] or []:
                    writes[destination,x['base_ptr']].extend((a,b,tid) for a,b in intervals(x))
                for x in ts[tid]['inputs'] or []:
                    if x['base_ptr'] in {y['base_ptr'] for y in ts[lo]['outputs'] or []}:
                        reads[r,x['base_ptr']].extend((a,b,tid) for a,b in intervals(x))
            for base, ws in writes.items():
                ws.sort(); prior = None
                for item in ws:
                    if prior is not None: assert prior[1] <= item[0], (r, lo, base, prior, item)
                    prior = item
                for a,b,i in reads[base]:
                    assert not any(c < b and a < d and j != i for c,d,j in ws)
            stages.append((r, lo, hi))
            safety.append(dict(rank=r, lo=lo, hi=hi, task_type=ts[lo]['task_type'],
                               tiles=hi-lo, disjoint_writes=True, prior_stage_producers=True))
        lo = hi

timings = []; owners = []
for case in CASES:
    tt = []; oo = []
    for r in range(4):
        with np.load(INPUT / case / 'profile-reference' / f'task-timings-rank{r}.npz', allow_pickle=False) as f:
            tt.append(f['timing'][6]); oo.append(f['owners'])
    timings.append(tt); owners.append(oo)
duration = np.asarray(timings, np.int64); owner = np.asarray(owners, np.int16)
D, R, E, _ = duration.shape
assert (D, R, E) == (3, 4, 17)
assert (owner[:, :, :, 2:] >= 0).all() and (owner[:, :, :, 2:] < W).all()
assert (duration[:, :, :, 2:] > 0).all()
with (OUT / 'model.bin').open('wb') as f:
    f.write(struct.pack('<7i', N,E,D,W,len(events),len(stages),0x2435470))
    for a in (needed, np.asarray(roots,np.int32), np.asarray(ends,np.int32), tasks,
              owner, duration, np.asarray(stages,np.int32)):
        f.write(a.tobytes(order='C'))
audit = dict(cases=CASES, tasks_per_rank=N, epochs=E, ranks=4, workers=W,
             stage_count=len(stages), movable_tasks=sum(h-l for _,l,h in stages),
             model_sha256=hashlib.sha256((OUT/'model.bin').read_bytes()).hexdigest(),
             graph_sha256=[hashlib.sha256(json.dumps(g,sort_keys=True,separators=(',',':')).encode()).hexdigest() for g in graphs],
             stages=safety, invariant=('Stage boundaries, attention slots and END fixed; independent tiles within math/send/reduction stages only' if REDUCE else 'Stage boundaries, reduction/attention slots and END fixed; independent math/send tiles only' if COMM else 'Stage boundaries, comm/reduction/attention slots and END fixed; independent math tiles only'),
             limitation='Measured durations fixed; signaling/transport/dispatch zero. Bound changes are not GPU speedups.')
(OUT/'model-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps({k:v for k,v in audit.items() if k!='stages'},indent=2))

# Cross-check native baseline against the previously used Python bound.
source = BASE.parent / 'worker-capacity-20261122/analyze-wait-causes.py'
nodes = [n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('event_key','dependency_bound')]
namespace = dict(np=np, Counter=Counter, INVALID=INVALID, TAG=TAG)
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),namespace)
expected=[]
for d in range(D):
    synthetic=[]
    for r in range(4):
        t=np.zeros((7,E,N),np.int64); t[6]=duration[d,r]; synthetic.append(t)
    bound=namespace['dependency_bound'](graphs,synthetic,owner[d],auxiliary,W,queued=True)[0][0]
    expected.append(int(bound)); print('PYTHON_BASELINE',CASES[d],int(bound),flush=True)
(OUT/'python-baseline.json').write_text(json.dumps(expected)+'\n')

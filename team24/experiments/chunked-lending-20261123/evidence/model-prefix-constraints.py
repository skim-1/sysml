"""Fixed-duration bound including the new scheduler-to-compute phase edges.
Uses the prior whole-pass instrumented durations, not new GPU observations.
"""
from pathlib import Path
from collections import Counter
import ast,json,sys
import numpy as np

root=Path(sys.argv[1]);prior=root.parent/'dynamic-unified-20261123-24'
source=(prior/'analyze-wait-causes.py').read_text();tree=ast.parse(source)
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['event_key','dependency_bound']]
ns=dict(np=np,Counter=Counter,TAG=0x1e00000000000000,INVALID=0x7ffffffffffffffe)
exec(compile(ast.Module(body=functions,type_ignores=[]),str(prior/'analyze-wait-causes.py'),'exec'),ns)
fn=ast.unparse(next(n for n in functions if n.name=='dependency_bound'))
fn=fn.replace('workers, queued=False)', 'workers, queued=False, admission=None)')
needle='                worker = int(owners[rank][epoch, tid])'
# ast.unparse normalizes indentation to four spaces per level.
assert fn.count(needle)==1
fn=fn.replace(needle,'''                if admission is not None:
                    src=int(admission[rank][epoch,tid])
                    if src>=2:
                        parent_node=(epoch*4+rank)*(N-2)+src-2
                        assert src<tid
                        if finish[parent_node]>when:
                            when=int(finish[parent_node]);parent=parent_node;selected_cause=4
'''+needle)
exec(compile(fn,'<dependency bound with phase admission>','exec'),ns)
folder=prior/'profile-fast';graphs=[json.loads((folder/'compiled'/f'task_graph_rank{r}.json').read_text()) for r in range(4)]
timing=[];owners=[]
for rank in range(4):
    with np.load(folder/f'task-timings-rank{rank}.npz') as data:
        timing.append(data['timing']);owners.append(data['owners'])
N=len(graphs[0]['all_tasks']);E=timing[0].shape[1];W=104;S=32;L=4
aux=[{} for _ in range(4)]
for rank,g in enumerate(graphs):
    writers={}
    for tid,t in enumerate(g['all_tasks'][1:],1):
        if t['task_type']==107:
            a=t['inputs'][0];aux[rank][tid]=writers[a['base_ptr'],a['offset']]
        if t['task_type']!=301:
            for a in t['outputs'] or []:writers[a['base_ptr'],a['offset']]=t['trigger_event']
q,rem=divmod(W,S)
first=lambda sid:(q+1)*sid if sid<rem else q*sid+rem
rows=[]
for chunk_rows in [0,4,16,64]:
    admission=None
    if chunk_rows:
        admission=[np.zeros((E,N),np.int32) for _ in range(4)]
        width=W*chunk_rows
        for rank in range(4):
            for epoch in range(E):
                for block in range(4,8):
                    lo=first(block*4);hi=first((block+1)*4) if block<7 else W
                    mask=(owners[rank][epoch]>=lo)&(owners[rank][epoch]<hi)
                    ids=np.flatnonzero(mask);chunk=(ids-2)//width;ids=ids[chunk>0];chunk=chunk[chunk>0]
                    borrowed=100+block-4
                    borrowed_ids=np.flatnonzero(owners[rank][epoch]==borrowed)
                    at=np.searchsorted(borrowed_ids,2+chunk*width)-1
                    assert (at>=0).all()
                    admission[rank][epoch,ids]=borrowed_ids[at]
    best,pred,finish,cause=ns['dependency_bound'](graphs,timing,owners,aux,W,queued=True,admission=admission)
    chain=[];node=best[1]
    while node>=0:
        chain.append(int(cause[node]));node=int(pred[node])
    rows.append(dict(chunk_rows=chunk_rows,queue_and_phase_chain_bound_ms=best[0]/1e6,
                     selected_path_phase_admission_edges=chain.count(4)))
    print('PREFIX_CONSTRAINT_BOUND',rows[-1],flush=True)
    if chunk_rows==0:
        old=json.loads((prior/'wait-causes-and-global-bounds.json').read_text())
        assert best[0]/1e6==next(r['fixed_queue_chain_bound_ms'] for r in old if r['case']=='profile-fast')
        base=best[0]/1e6
    rows[-1]['additional_constraint_bound_ms_vs_whole']=best[0]/1e6-base
result=dict(duration_source=str(folder),trained_on_prior_instrumented_run=True,rows=rows,
    limits=['Same fixed recorded task durations for all plans; not predicted uninstrumented latency.',
            'Dispatch, role-switch, signaling and transport costs are relaxed to zero.',
            'Each lender must finish its borrowed prefix before publishing the next prefix to its assigned worker group.',
            'Whole-pass model omits its measured upfront admission delay. This comparison only isolates added ordering constraints.',
            'This model does not prove CUDA memory ordering or numerical correctness.'])
(root/'prefix-constraint-model.json').write_text(json.dumps(result,indent=2)+'\n')

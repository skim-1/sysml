"""Independently replay selected plans using the earlier Python bound model."""
from pathlib import Path
from collections import Counter,defaultdict
import ast,copy,json,numpy as np
p=Path(__file__).resolve().parent
source=p.parent/'worker-capacity-20261122/analyze-wait-causes.py'
tree=ast.parse(source.read_text())
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('event_key','dependency_bound')]
class Permute(ast.NodeTransformer):
    def visit_For(self,node):
        node=self.generic_visit(node)
        if isinstance(node.target,ast.Name) and node.target.id=='tid':
            node.target.id='position'
            inner=node.body[0]
            assert isinstance(inner,ast.For)
            inner.body.insert(0,ast.parse('tid = maps[rank][position]').body[0])
        return node
functions=Permute().visit(ast.Module(body=copy.deepcopy(functions),type_ignores=[]))
ast.fix_missing_locations(functions)
ns=dict(Counter=Counter,np=np,INVALID=0x7ffffffffffffffe,TAG=0x1e00000000000000)
exec(compile(functions,str(source),'exec'),ns)
audit=json.loads((p/'model-audit.json').read_text());cases=audit['cases']
graphs=[json.loads((p/'inputs'/cases[0]/'profile-reference/compiled'/f'task_graph_rank{r}.json').read_text()) for r in range(4)]
N=len(graphs[0]['all_tasks']);aux=[];producers=defaultdict(list)
for r,g in enumerate(graphs):
    writers={};a={}
    for i,t in enumerate(g['all_tasks'][1:],1):
        if t['task_type']==107:
            x=t['inputs'][0];a[i]=writers[x['base_ptr'],x['offset']]
        if t['task_type']!=301:
            for x in t['outputs'] or []:writers[x['base_ptr'],x['offset']]=t['trigger_event']
        if t['trigger_event']!=ns['INVALID']:producers[ns['event_key'](t['trigger_event'])].append((r,i))
    aux.append(a)
timings=[];owners=[]
for case in cases:
    tt=[];oo=[]
    for r in range(4):
        with np.load(p/'inputs'/case/'profile-reference'/f'task-timings-rank{r}.npz') as f:tt.append(f['timing']);oo.append(f['owners'])
    timings.append(tt);owners.append(oo)
rows=[]
for kind,folder in [('math',p),('communication',p/'communication'),('reductions',p/'reductions')]:
    maps=json.loads((folder/'best-maps.json').read_text());inverse=[np.argsort(m) for m in maps]
    for mapping in maps:
        assert sorted(mapping)==list(range(N)) and mapping[:2]==[0,1] and mapping[-1]==N-1
    edges=0
    for r,g in enumerate(graphs):
        for i,t in enumerate(g['all_tasks'][2:],2):
            for e in (t['dependent_event'],aux[r].get(i,ns['INVALID'])):
                if e==ns['INVALID']:continue
                for pr,pt in producers[ns['event_key'](e)]:
                    assert inverse[pr][pt]<inverse[r][i],(kind,r,i,pr,pt)
                    edges+=1
    result=json.loads((folder/'result.json').read_text());native=json.loads((folder/'native-baseline.json').read_text());expected=json.loads((folder/'python-baseline.json').read_text());assert native==expected
    replay=[]
    for d,case in enumerate(cases):
        oo=[]
        for r in range(4):
            new=np.full_like(owners[d][r],-1);new[:,np.asarray(maps[r][2:])]=owners[d][r][:,2:];oo.append(new)
        ns['maps']=maps
        value=int(ns['dependency_bound'](graphs,timings[d],oo,aux,100,queued=True)[0][0])
        assert value==result['candidate_ns'][d],(kind,case,value,result['candidate_ns'][d])
        assert value<native[d]
        replay.append(dict(case=case,candidate_bound_ns=value,baseline_bound_ns=native[d]))
        print('PASS independent full17 replay',kind,case,value,flush=True)
    rows.append(dict(family=kind,declared_and_auxiliary_edges_verified=edges,exact_once=True,
                     control_positions_fixed=True,data_and_fifo_edges_acyclic=True,
                     independent_python_and_native_models_agree=True,replays=replay))
(p/'cpu-validation.json').write_text(json.dumps(rows,indent=2)+'\n')

"""Nonselective model check using the newer warmed FIFO trace from run 26."""
from pathlib import Path
from collections import Counter
import ast,copy,json,sys,numpy as np
p=Path(sys.argv[1]);capture=p.parent/'fifo-identity-20261123-26/profile-reference'
source=p/'analyze-wait-causes.py';nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ['event_key','dependency_bound']]
class Permute(ast.NodeTransformer):
    def visit_For(self,node):
        node=self.generic_visit(node)
        if isinstance(node.target,ast.Name) and node.target.id=='tid':
            node.target.id='position';node.body[0].body.insert(0,ast.parse('tid=maps[rank][position]').body[0])
        return node
module=Permute().visit(ast.Module(body=copy.deepcopy(nodes),type_ignores=[]));ast.fix_missing_locations(module)
ns=dict(Counter=Counter,np=np,INVALID=0x7ffffffffffffffe,TAG=0x1e00000000000000);exec(compile(module,str(source),'exec'),ns)
graphs=[json.loads((capture/'compiled'/f'task_graph_rank{r}.json').read_text()) for r in range(4)]
aux=[];timing=[];owners=[];N=len(graphs[0]['all_tasks'])
for r,g in enumerate(graphs):
    a={};writers={}
    for i,t in enumerate(g['all_tasks'][1:],1):
        if t['task_type']==107:
            x=t['inputs'][0];a[i]=writers[x['base_ptr'],x['offset']]
        if t['task_type']!=301:
            for x in t['outputs'] or []:writers[x['base_ptr'],x['offset']]=t['trigger_event']
    aux.append(a)
    with np.load(capture/f'task-timings-rank{r}.npz') as f:timing.append(f['timing']);owners.append(f['owners'])
ns['maps']=[list(range(N)) for _ in range(4)]
baseline=int(ns['dependency_bound'](graphs,timing,owners,aux,100,queued=True)[0][0]);rows=[]
for family in ['math','communication','reductions']:
    maps=json.loads((p/'search'/family/'best-maps.json').read_text());ns['maps']=maps;oo=[]
    for r in range(4):
        a=np.full_like(owners[r],-1);a[:,np.asarray(maps[r][2:])]=owners[r][:,2:];oo.append(a)
    value=int(ns['dependency_bound'](graphs,timing,oo,aux,100,queued=True)[0][0])
    rows.append(dict(family=family,baseline_bound_ns=baseline,candidate_bound_ns=value,reduction_ns=baseline-value))
    print('WARM_MODEL',family,baseline,value,baseline-value,flush=True)
(p/'warm-model-check.json').write_text(json.dumps(dict(capture=str(capture),warmups=10,passes=17,
    used_for_search_or_candidate_selection=False,results=rows,
    limit='Unseen instrumented durations fixed; model validation only, not a GPU latency prediction or extra independent GPU benchmark.'),indent=2)+'\n')

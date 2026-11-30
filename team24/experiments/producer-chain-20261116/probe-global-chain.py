from pathlib import Path
import json,collections,numpy as np,time
P=Path('outputs/trace-attribution-20261109');case='long';trial=5
G=[json.load(open(P/'graphs'/f'four-{case}-task_graph_{r}.json')) for r in range(4)]
N=len(G[0]['all_tasks']); es={};prods=collections.defaultdict(list)
for r,g in enumerate(G):
 for t,x in enumerate(g['all_tasks'][2:],2):
  prods[x['trigger_event']].append((r,t));es.setdefault(x['trigger_event'],len(es))
for r,g in enumerate(G):
 for t,x in enumerate(g['all_tasks'][2:],2):
  d=x['dependent_event']
  if d==9223372036854775806:continue
  pp=prods[d];assert len(pp)==g['all_events'][d&0xffffffff]['num_triggers']
  assert all(pt<t for pr,pt in pp)
dep=np.full((4,N),-1,dtype=np.int32);sig=dep.copy();types=dep.copy();ends=[]
for r,g in enumerate(G):
 for t,x in enumerate(g['all_tasks'][2:],2):
  if x['dependent_event']!=9223372036854775806:dep[r,t]=es[x['dependent_event']]
  sig[r,t]=es[x['trigger_event']];types[r,t]=x['task_type']
 ends.append([es[e] for e,pp in prods.items() if (e>>32)&0xffff==r and g['all_events'][e&0xffffffff]['event_type']==910])
A=[np.load(P/f'4g-{case}-r{r}-t{trial}-mapped.npz')['tasks'] for r in range(4)]
I=len(A[0]);D=np.stack([a[:,:,1]-a[:,:,0] for a in A],axis=1)
for sendweight in [False,True]:
 dp=np.zeros((I,4,N),np.int64);prev=np.full((I,4,N),-1,np.int64);oldends=[(-1,0)]*4
 tick=time.monotonic()
 for it in range(I):
  best=np.zeros(len(es),np.int64);bp=np.full(len(es),-1,np.int64)
  for t in range(2,N):
   for r in range(4):
    e=dep[r,t]
    parent,base=(int(bp[e]),int(best[e])) if e>=0 else oldends[r]
    dur=int(D[it,r,t]) if sendweight or types[r,t]!=301 else 0
    val=base+dur;dp[it,r,t]=val;prev[it,r,t]=parent
    se=sig[r,t]
    if val>best[se]:best[se]=val;bp[se]=(it*4+r)*N+t
  oldends=[max(((int(bp[e]),int(best[e])) for e in ends[r]),key=lambda x:x[1]) for r in range(4)]
 end=int(dp.argmax());path=[];cur=end
 while cur>=0:
  it,r,t=np.unravel_index(cur,dp.shape);path.append((int(it),int(r),int(t),int(types[r,t]),int(D[it,r,t])));cur=int(prev[it,r,t])
 totals=collections.Counter()
 for it,r,t,ty,d in path:totals[ty]+=d if sendweight or ty!=301 else 0
 print('sendweight',sendweight,'chain_ms',int(dp.max())/1e6,'types_ms',{k:v/1e6 for k,v in totals.items()},'nodes',len(path),'seconds',time.monotonic()-tick,flush=True)
 Path(f'outputs/producer-chain-20261116/probe-chain-{int(sendweight)}.json').write_text(json.dumps({'span_ms':int(dp.max())/1e6,'by_type_ms':{k:v/1e6 for k,v in totals.items()},'path':list(reversed(path))},indent=2))

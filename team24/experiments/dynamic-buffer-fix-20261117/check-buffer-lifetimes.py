"""Data-DAG reachability of consumer completion before buffer reuse.
No measured durations, GPU clock comparisons, or assumed task speed.
"""
from pathlib import Path
from collections import defaultdict,Counter
import json,bisect
P=Path(__file__).resolve().parent
G=[json.loads((P.parent/'trace-attribution-20261109/graphs'/f'four-long-task_graph_{r}.json').read_text()) for r in range(4)]
N=len(G[0]['all_tasks']);R=4;INVALID=0x7ffffffffffffffe
phases=[];starts=[];prod=Counter();evphase={}
for r,g in enumerate(G):
 seen={};st=[]
 for t,x in enumerate(g['all_tasks'][2:],2):
  prod[x['trigger_event']]+=1
  if x['task_type']==107 and x['trigger_event'] not in seen:
   p=len(st);seen[x['trigger_event']]=p;st.append(t);evphase[x['trigger_event']]=(r,p)
 phases.append(seen);starts.append(st);assert len(st)==72
oldends=[0]*R;missing=Counter();checked=Counter();witnesses=[]
for it in range(2):
 masks=defaultdict(int);counts=Counter()
 for t in range(2,N):
  for r,g in enumerate(G):
   x=g['all_tasks'][t];d=x['dependent_event'];sig=x['trigger_event']
   if d==INVALID:mask=oldends[r]
   else:assert counts[d]==prod[d],(it,r,t,d);mask=masks[d]
   if x['task_type']==301:
    phase=bisect.bisect_right(starts[r],t);assert phase<72;globalphase=it*72+phase;target=(sig>>32)&0xffff
    for buffers in [1,2]:
     old=globalphase-buffers
     if old<0:continue
     oldit,oldphase=divmod(old,72);bit=(oldit*R+target)*72+oldphase;ordered=bool(mask&(1<<bit));checked[buffers]+=1
     if not ordered:
      missing[buffers]+=1
      if len(witnesses)<3:witnesses.append({'iteration':it+1,'sender_rank':r,'send_task':t,'target_rank':target,'send_phase':phase,'buffers':buffers,'previous_consumer_phase':oldphase,'consumer_completion_is_a_data_ancestor':False})
   masks[sig]|=mask;counts[sig]+=1
   if counts[sig]==prod[sig] and sig in evphase:
    rr,p=evphase[sig];masks[sig]|=1<<((it*R+rr)*72+p)
 oldends=[masks[g['all_tasks'][-1]['trigger_event']] for g in G]
assert missing[1]>0 and missing[2]==0
out={'scope':'four-rank 96-worker graph; two sequential graph passes, rank-local end-to-next-root edges; 72 ordered allreduces/pass','checked_sends_by_buffer_count':dict(checked),'sends_without_a_required_consumer_completion_ancestor':{str(k):missing[k] for k in [1,2]},'witnesses':witnesses,'two_buffers_pass':True,'limit':'Reachability validates communication-buffer reuse ordering, not all kernel arithmetic or the dynamic implementation.'}
(P/'buffer-lifetime-proof.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

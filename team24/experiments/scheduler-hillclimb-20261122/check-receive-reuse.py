"""Receive-buffer reuse ordering in actual W100 graph + local-readiness edges.
No durations, clocks, or assumed FIFO timing. Two buffers alternate phases.
"""
from pathlib import Path
from collections import defaultdict,Counter
import json,bisect,tarfile
P=Path(__file__).resolve().parent
with tarfile.open(P.parent/'dynamic-stage-capture-20261117/task-graphs-w100.tar.gz') as f:G=[json.load(f.extractfile(f'task_graph_rank{r}.json')) for r in range(4)]
N=len(G[0]['all_tasks']);INVALID=0x7ffffffffffffffe;producer_counts=Counter(t['trigger_event'] for g in G for t in g['all_tasks'][2:])
starts=[];evphase={};local={}
for rank,g in enumerate(G):
 st=[];seen={};writers={}
 for task,t in enumerate(g['all_tasks'][2:],2):
  if t['task_type']==107:
   k=(t['inputs'][0]['base_ptr'],t['inputs'][0]['offset']);local[rank,task]=writers[k]
   if t['trigger_event'] not in seen:seen[t['trigger_event']]=len(st);st.append(task);evphase[t['trigger_event']]=(rank,seen[t['trigger_event']])
  if t['task_type']!=301:
   for o in t['outputs'] or []:writers[o['base_ptr'],o['offset']]=t['trigger_event']
 assert len(st)==72;starts.append(st)
oldends=[0]*4;missing=Counter();checked=Counter();first=[]
for epoch in range(17):
 masks=defaultdict(int);counts=Counter()
 for task in range(2,N):
  for rank,g in enumerate(G):
   t=g['all_tasks'][task];dep=t['dependent_event'];sig=t['trigger_event']
   if dep==INVALID:mask=oldends[rank]
   else:assert counts[dep]==producer_counts[dep];mask=masks[dep]
   if (rank,task) in local:
    own=local[rank,task];assert counts[own]==producer_counts[own];mask|=masks[own]
   if t['task_type']==301:
    phase=bisect.bisect_right(starts[rank],task);target=(sig>>32)&0xffff
    for buffers in [1,2]:
     old=epoch*72+phase-buffers
     if old<0:continue
     old_epoch,old_phase=divmod(old,72);bit=(old_epoch*4+target)*72+old_phase
     checked[buffers]+=1
     if not(mask>>bit&1):
      missing[buffers]+=1
      if len(first)<4:first.append({'epoch':epoch+1,'rank':rank,'send':task,'target':target,'phase':phase,'buffers':buffers,'old_consumer_phase':old_phase})
   masks[sig]|=mask;counts[sig]+=1
   if counts[sig]==producer_counts[sig] and sig in evphase:
    rr,phase=evphase[sig];masks[sig]|=1<<((epoch*4+rr)*72+phase)
 oldends=[masks[g['all_tasks'][-1]['trigger_event']] for g in G]
assert missing[2]==0
out={'actual_graph':'W100, 4 ranks, 17 passes, local-producer readiness edges included','checked_writes':dict(checked),'writes_without_old_full_receive_phase_completion_ancestor':{str(b):missing[b] for b in [1,2]},'witnesses':first,'limit':'Missing one-buffer paths demonstrate no guarantee, not proof a particular GPU run raced. Two-buffer check is stricter than tile-wise reuse because it requires the old whole receive phase complete.'}
(P/'receive-reuse-proof.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

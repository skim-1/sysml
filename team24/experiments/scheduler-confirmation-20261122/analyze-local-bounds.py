"""Reconstruct profiled FIFO tasks and local dependency-chain bounds.
Remote readiness is relaxed (free), so these are valid *local* lower bounds,
not a claim to have measured a global critical path across unaligned GPUs.
"""
from pathlib import Path
from collections import Counter
import csv,json,sys,numpy as np
p=Path(sys.argv[1]);results=[];INVALID=0x7ffffffffffffffe;TAG=0x1e00000000000000
for folder in sorted(p.glob('profile-*')):
 if not(folder/'output.json').exists():continue
 meta=json.loads((folder/'compiled/kernel_metadata_rank0.json').read_text());W=meta['num_workers'];S=meta['num_local_schedulers'];L=meta.get('lending_blocks',0);blocks=S//4;dynamic=meta['runtime_policy'] in ('dynamic','dynamic_sync','dynamic_state');stable=meta.get('stable_root_assignment',False)
 q,rem=divmod(W,S);groups=[]
 for sid in range(S):
  lo=(q+1)*sid if sid<rem else q*sid+rem;groups.append((lo,lo+q+(sid<rem)))
 for rank in range(4):
  path=folder/f'assigned.rank{rank}.trial-00.csv'
  if not path.exists():continue
  g=json.loads((folder/'compiled'/f'task_graph_rank{rank}.json').read_text());tasks=g['all_tasks'];N=len(tasks);types=np.array([t['task_type'] for t in tasks]);records=[[] for _ in range(W)];markers=[]
  with path.open() as f:
   reader=csv.reader(f);head=next(reader);ix={k:head.index(k) for k in ['actor','block_id','event_no','event_type','start_ns','end_ns']}
   for row in reader:
    if row[ix['actor']]!='worker':continue
    num=int(row[ix['event_no']]);a=int(row[ix['start_ns']]);b=int(row[ix['end_ns']]);physical=int(row[ix['block_id']]);w=physical-(blocks-L) if dynamic and physical>=W-L else physical
    if num==29:markers.append((a,w))
    if int(row[ix['event_type']])==0 and (8<=num<=28 or num==31):records[w].append((a,b,301 if num==31 else num+93))
  markers.sort();E=len(markers);assert E>0;expected=[[] for _ in range(W)];owner=np.full((E,N),-1,np.int16);nextw=[lo for lo,hi in groups]
  for epoch,(tm,w) in enumerate(markers):
   sid=next(i for i,(lo,hi) in enumerate(groups) if lo<=w<hi);lo,hi=groups[sid];assert nextw[sid]==w
   owner[epoch,1]=w
   if not stable:nextw[sid]=lo if w==hi-1 else w+1
   for sid,(lo,hi) in enumerate(groups):
    for base in range(2,N,W):
     for j in range(lo,hi):
      tid=base+j
      if tid>=N:continue
      w=nextw[sid];expected[w].append((epoch,tid));owner[epoch,tid]=w;nextw[sid]=lo if w==hi-1 else w+1
  start=np.zeros((E,N),np.int64);end=np.zeros_like(start)
  for w in range(W):
   assert len(records[w])==len(expected[w]),(folder.name,rank,w,len(records[w]),len(expected[w]))
   for (a,b,kind),(epoch,tid) in zip(records[w],expected[w]):assert kind==types[tid];start[epoch,tid]=a;end[epoch,tid]=b
  assert np.all(end[:,2:]>start[:,2:]);dur=end-start
  aux={};writers={};producer_ids={}
  for tid,t in enumerate(tasks[2:],2):
   if t['task_type']==107:
    x=t['inputs'][0];key=(x['base_ptr'],x['offset']);aux[tid]=writers[key]
   if t['task_type']!=301:
    for o in t['outputs'] or []:writers[o['base_ptr'],o['offset']]=t['trigger_event']
   sig=t['trigger_event']
   if not(sig&TAG) and ((sig>>32)&0xffff)==rank:producer_ids.setdefault(sig,[]).append(tid)
  checks=0
  for epoch in range(E):
   for tid,t in enumerate(tasks[2:],2):
    deps=[];dep=t['dependent_event']
    if dep!=INVALID and not(dep&TAG) and dep in producer_ids:deps.append(dep)
    if tid in aux:deps.append(aux[tid])
    for dep in deps:
     assert start[epoch,tid]>=max(end[epoch,x] for x in producer_ids[dep]),(folder.name,rank,epoch,tid,dep)
     checks+=1
  bounds=[]
  for queues in [False,True]:
   old_end=0;max_finish=0;previous=np.zeros(W,np.int64)
   for epoch in range(E):
    base=old_end
    if queues:base=max(base,int(previous[owner[epoch,1]]))
    ready={tasks[1]['trigger_event']:base};counts=Counter();event_max={}
    for tid,t in enumerate(tasks[2:],2):
     when=base;dep=t['dependent_event']
     if dep!=INVALID and not(dep&TAG):assert dep in ready;when=max(when,ready[dep])
     if tid in aux:assert aux[tid] in ready;when=max(when,ready[aux[tid]])
     w=owner[epoch,tid]
     if queues:when=max(when,int(previous[w]))
     finish=when+int(dur[epoch,tid]);previous[w]=finish;max_finish=max(max_finish,finish);sig=t['trigger_event']
     if not(sig&TAG) and ((sig>>32)&0xffff)==rank:
      counts[sig]+=1;event_max[sig]=max(event_max.get(sig,0),finish);needed=g['all_events'][sig&0xffffffff]['num_triggers'];assert counts[sig]<=needed
      if counts[sig]==needed:ready[sig]=event_max[sig]
    old_end=ready[tasks[-1]['trigger_event']]
   bounds.append(max_finish/1e6)
  result={'case':folder.name,'rank':rank,'passes':E,'mapped_tasks':E*(N-2),'task_counts_and_types_match_fifo_replay':True,'local_compute_release_order_checks':checks,'work_bound_ms':float(dur[:,2:].sum()/W/1e6),'local_dependency_chain_bound_ms':bounds[0],'local_queue_constrained_chain_ms':bounds[1],'limit':'Remote dependencies are relaxed. Bounds hold measured task durations fixed, omit signaling/dispatch cost, and do not predict uninstrumented speedup. Queue-constrained bound is specific to the observed FIFO assignment, not a universal lower bound.'}
  results.append(result);print('LOCAL_BOUND',folder.name,rank,bounds,flush=True)
(p/'local-chain-bounds.json').write_text(json.dumps(results,indent=2)+'\n')

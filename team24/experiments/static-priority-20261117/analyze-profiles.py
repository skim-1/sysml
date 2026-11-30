"""Replay FIFO worker execution using the *actual* saved dispatch tables.
No comparison of timestamps across GPUs. Run after profile exports finish.
"""
from pathlib import Path
import csv,json,collections,sys,time
import numpy as np
root=Path(sys.argv[1]);out=root/'profile-analysis';out.mkdir(exist_ok=True)
INVALID=0x7ffffffffffffffe;TAG=0x1e00000000000000
PH={1:'queue_load',2:'poll',3:'signaling',30:'barrier',31:'communication'}
summary={}
for policy in ['fifo','static_control','static_critical']:
 folder=root/f'profile-{policy}'
 if not (folder/'output.json').exists():continue
 policyrows=[]
 for rank in range(4):
  tick=time.monotonic();g=json.loads((folder/'compiled'/f'task_graph_rank{rank}.json').read_text());tasks=g['all_tasks'];n=len(tasks);types=np.array([x['task_type'] for x in tasks])
  mapping=list(range(n)) if policy=='fifo' else json.loads((folder/'compiled'/f'dispatch_audit_rank{rank}.json').read_text())['dispatch_mapping']
  records=[[] for _ in range(96)];state=[{} for _ in range(96)];lastend=[0]*96;markers=[];phase=collections.Counter();life=[];workerlife=0;sch=collections.Counter()
  path=folder/f'assigned.rank{rank}.trial-00.csv'
  with path.open() as f:
   reader=csv.reader(f);h=next(reader);idx={k:h.index(k) for k in ['actor','block_id','event_no','event_type','start_ns','end_ns']}
   for row in reader:
    actor=row[idx['actor']];num=int(row[idx['event_no']]);a=int(row[idx['start_ns']]);b=int(row[idx['end_ns']]);w=int(row[idx['block_id']]);kind=int(row[idx['event_type']]);assert b>=a
    if num in [0,4]:life.extend([a,b])
    if actor=='scheduler':
     if num==5:sch['queue']+=b-a
     elif num==6:sch['processing']+=b-a
     continue
    if actor!='worker':continue
    if num==0:workerlife+=b-a;continue
    if num==29:markers.append((a,w));continue
    if kind!=0:continue
    assert a>=lastend[w];lastend[w]=b
    phase['compute' if 8<=num<=28 else PH[num]]+=b-a
    st=state[w]
    if num==2:st['poll']=(a,b)
    elif num==30:st['barrier']=(a,b)
    elif 8<=num<=28 or num==31:
     assert 'poll' in st and 'barrier' in st
     records[w].append([a,b,*st.pop('poll'),0,0,*st.pop('barrier'),w,num])
    elif num==3:
     if records[w] and records[w][-1][4]==0:records[w][-1][4:6]=[a,b]
  markers.sort();assert len(markers)==17;times=np.array([a for a,w in markers]);A=np.zeros((17,n,10),np.int64);nextw=[2*s for s in range(48)];expected={}
  for it,(tm,w) in enumerate(markers):
   assert nextw[w//2]==w;nextw[w//2]^=1;qs=[[] for _ in range(96)]
   for sid in range(48):
    for base in range(2,n,96):
     for j in [2*sid,2*sid+1]:
      slot=base+j
      if slot<n:qs[nextw[sid]].append(mapping[slot]);nextw[sid]^=1
   for w in range(96):expected[it,w]=qs[w]
  for w,rs in enumerate(records):
   ar=np.array(rs,dtype=np.int64);its=np.searchsorted(times,ar[:,0],side='right')-1
   for it in range(17):
    observed=ar[its==it];ids=expected[it,w];assert len(observed)==len(ids),(policy,rank,it,w)
    assert np.all(observed[:,4]>0);observed_types=np.where(observed[:,9]==31,301,observed[:,9]+93)
    assert np.array_equal(observed_types,types[ids]),(policy,rank,it,w,'task types')
    A[it,ids]=observed
  assert np.all(A[:,2:,0]>0) and np.all(A[:,2:,1]<=A[:,2:,4])
  np.savez_compressed(out/f'{policy}-r{rank}-mapped.npz',tasks=A,times=times,types=types)
  producers=collections.defaultdict(list);consumers=collections.defaultdict(list)
  for t,x in enumerate(tasks[2:],2):producers[x['trigger_event']].append(t);consumers[x['dependent_event']].append(t)
  ready=np.zeros((17,n),np.int64);ready[:,2]=times;local=[];remote=[];localtotals=np.zeros(3,np.int64)
  for event,cc in consumers.items():
   if event==INVALID:continue
   if event&TAG:remote.extend(cc);continue
   pp=producers[event];assert len(pp)==g['all_events'][event&0xffffffff]['num_triggers']
   lo=A[:,pp,4].max(axis=1);hi=A[:,pp,5].max(axis=1);ready[:,cc]=hi[:,None];local.append((event,pp,cc))
   assert np.all(A[:,cc,3]>=lo[:,None]),(policy,rank,'consumer before local release')
   ps=A[:,cc,2];pe=A[:,cc,3]
   localtotals+=np.array([np.maximum(0,np.minimum(pe,lo[:,None])-ps).sum(),np.maximum(0,np.minimum(pe,hi[:,None])-np.maximum(ps,lo[:,None])).sum(),np.maximum(0,pe-np.maximum(ps,hi[:,None])).sum()])
  producer_ready_wait=0;selected_before_execution=0
  for event,pp,cc in local:
   for it in range(17):
    producer=pp[int(np.argmax(A[it,pp,4]))];ps=A[it,cc,2];pe=A[it,cc,3];cs=A[it,producer,0]
    selected_before_execution+=int(np.maximum(0,np.minimum(pe,cs)-ps).sum())
    if ready[it,producer]>0:producer_ready_wait+=int(np.maximum(0,np.minimum(pe,cs)-np.maximum(ps,ready[it,producer])).sum())
  span=max(life)-min(life);phase_ms={k:v/96/1e6 for k,v in phase.items()};work=(phase['compute']+phase['communication'])/96
  result={'policy':policy,'rank':rank,'passes':17,'tasks_replayed':17*(n-2),'all_task_counts_types_and_local_release_checks_pass':True,
   'actor_span_ms':span/1e6,'work_bound_ms':work/1e6,'work_bound_gap_ms':(span-work)/1e6,
   'phase_ms_per_worker':phase_ms,'unclassified_gap_ms':(span-work)/1e6-sum(v for k,v in phase_ms.items() if k not in ['compute','communication']),
   'local_unfinished_ms_per_worker':int(localtotals[0])/96/1e6,'local_release_uncertainty_ms_per_worker':int(localtotals[1])/96/1e6,'local_confirmed_ready_poll_ms_per_worker':int(localtotals[2])/96/1e6,
   'remote_poll_ms_per_worker':int((A[:,remote,3]-A[:,remote,2]).sum())/96/1e6,
   'consumer_poll_before_selected_producer_execution_ms_per_worker':selected_before_execution/96/1e6,
   'consumer_poll_while_selected_local_producer_ready_unstarted_ms_per_worker':producer_ready_wait/96/1e6,
   'scheduler_processing_ms_per_warp':sch['processing']/48/1e6}
  (out/f'{policy}-r{rank}.json').write_text(json.dumps(result,indent=2)+'\n');policyrows.append(result)
  print('PROFILE_ANALYZED',policy,rank,'seconds',round(time.monotonic()-tick,1),flush=True)
 summary[policy]={'ranks':policyrows}
(root/'profile-analysis-summary.json').write_text(json.dumps(summary,indent=2)+'\n')

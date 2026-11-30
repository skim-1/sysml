"""Analyze assigned-profiler CSVs, including real per-CTA role transitions.
Task IDs are reconstructed from FIFO dispatch, not directly recorded IDs.
"""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json,sys,time
import numpy as np
root=Path(sys.argv[1]);out=root/'profile-analysis';out.mkdir(exist_ok=True)
INVALID=0x7ffffffffffffffe;TAG=0x1e00000000000000
PH={1:'queue_load',2:'poll',3:'signaling',30:'barrier',31:'communication'}
def partition(n,k,s):
 q,r=divmod(n,k);first=(q+1)*s if s<r else q*s+r
 return first,first+q+(s<r)
def merge(rows):
 result=[]
 for a,b in sorted(rows):
  if result and a<=result[-1][1]:result[-1][1]=max(b,result[-1][1])
  else:result.append([a,b])
 return result
def max_active(rows):
 events=sorted([(a,1) for a,b in rows]+[(b,-1) for a,b in rows]);active=best=0
 for t,d in events:active+=d;best=max(best,active)
 return best
summary={}
for folder in sorted(root.glob('profile-*')):
 if not (folder/'output.json').exists():continue
 meta=json.loads((folder/'output.json').read_text());W=meta['num_workers'];S=meta['num_scheduler_blocks'];dynamic=meta['runtime_policy']=='dynamic';L=meta['lending_blocks'] if dynamic else 0;base=W-L;perms=S-L
 result=[]
 for rank in range(4):
  cached=out/f'{folder.name}-r{rank}.json'
  if cached.exists():result.append(json.loads(cached.read_text()));continue
  tick=time.monotonic();g=json.loads((folder/'compiled'/f'task_graph_rank{rank}.json').read_text());ts=g['all_tasks'];n=len(ts);types=np.array([t['task_type'] for t in ts])
  records=[[] for _ in range(W)];states=[{} for _ in range(W)];lastend=[0]*W;markers=[];life=[];phase=Counter();scheduler=Counter();workerlife=0;roles=defaultdict(list);schedroles=defaultdict(list);loanranges=defaultdict(list);admissions=[];sms=defaultdict(set)
  path=folder/f'assigned.rank{rank}.trial-00.csv'
  with path.open() as f:
   reader=csv.reader(f);head=next(reader);idx={k:head.index(k) for k in ['actor','block_id','warp_group','sm_id','event_no','event_type','start_ns','end_ns']}
   for row in reader:
    actor=row[idx['actor']];num=int(row[idx['event_no']]);a=int(row[idx['start_ns']]);b=int(row[idx['end_ns']]);physical=int(row[idx['block_id']]);kind=int(row[idx['event_type']]);sm=int(row[idx['sm_id']]);warp=int(row[idx['warp_group']]);assert b>=a
    if num in [0,4]:life.extend([a,b])
    if actor=='scheduler':
     sms['scheduler',physical].add(sm)
     if num==4:schedroles[physical].append((a,b))
     if num==5:scheduler['queue']+=b-a
     if num==6:scheduler['processing_inclusive']+=b-a
     if num==8:admissions.append((a,b))
     if num==9:loanranges[physical].append((a,b))
     if num==10:scheduler['epoch_bound_wait']+=b-a
     continue
    if actor!='worker':continue
    sms['worker',physical].add(sm)
    w=physical
    if dynamic and physical>=base:
     assert physical>=base+perms
     w=physical-perms
    assert 0<=w<W
    if num==0:roles[physical].append((a,b));workerlife+=b-a;continue
    if num==29:markers.append((a,w));continue
    if kind!=0:continue
    assert a>=lastend[w];lastend[w]=b
    phase['compute' if 8<=num<=28 else PH[num]]+=b-a
    st=states[w]
    if num==2:st['poll']=(a,b)
    elif num==30:st['barrier']=(a,b)
    elif 8<=num<=28 or num==31:
     assert 'poll' in st and 'barrier' in st
     records[w].append([a,b,*st.pop('poll'),0,0,*st.pop('barrier'),w,num])
    elif num==3:
     if records[w] and records[w][-1][4]==0:records[w][-1][4:6]=[a,b]
  markers.sort();assert len(markers)==17;times=np.array([t for t,w in markers]);A=np.zeros((17,n,10),np.int64);groups=[partition(W,4*S,s) for s in range(4*S)];nextw=[a for a,b in groups];expected={}
  for it,(tm,w) in enumerate(markers):
   sid=next(s for s,(a,b) in enumerate(groups) if a<=w<b);a,b=groups[sid];assert nextw[sid]==w,(folder.name,rank,it,'begin assignment');nextw[sid]=a if w==b-1 else w+1
   qs=[[] for _ in range(W)]
   for s,(first,last) in enumerate(groups):
    for row in range((n-2+W-1)//W):
     for j in range(first,last):
      t=2+row*W+j
      if t<n:qs[nextw[s]].append(t);nextw[s]=first if nextw[s]==last-1 else nextw[s]+1
   for w in range(W):expected[it,w]=qs[w]
  for w,rs in enumerate(records):
   ar=np.array(rs,dtype=np.int64);its=np.searchsorted(times,ar[:,0],side='right')-1
   for it in range(17):
    observed=ar[its==it];ids=expected[it,w];assert len(observed)==len(ids),(folder.name,rank,it,w,len(observed),len(ids))
    assert np.all(observed[:,4]>0);ty=np.where(observed[:,9]==31,301,observed[:,9]+93);assert np.array_equal(ty,types[ids]),(folder.name,rank,it,w,'task types')
    A[it,ids]=observed
  assert np.all(A[:,2:,0]>0) and np.all(A[:,2:,1]<=A[:,2:,4])
  np.savez_compressed(out/f'{folder.name}-r{rank}-mapped.npz',tasks=A,times=times,types=types)
  producers=defaultdict(list);consumers=defaultdict(list)
  for t,x in enumerate(ts[2:],2):producers[x['trigger_event']].append(t);consumers[x['dependent_event']].append(t)
  localtotals=np.zeros(3,np.int64);remote=[]
  for event,cc in consumers.items():
   if event==INVALID:continue
   if event&TAG:remote.extend(cc);continue
   pp=producers[event];assert len(pp)==g['all_events'][event&0xffffffff]['num_triggers']
   lo=A[:,pp,4].max(axis=1);hi=A[:,pp,5].max(axis=1);ps=A[:,cc,2];pe=A[:,cc,3]
   assert np.all(pe>=lo[:,None]),(folder.name,rank,'consumer before local release')
   localtotals+=np.array([np.maximum(0,np.minimum(pe,lo[:,None])-ps).sum(),np.maximum(0,np.minimum(pe,hi[:,None])-np.maximum(ps,lo[:,None])).sum(),np.maximum(0,pe-np.maximum(ps,hi[:,None])).sum()])
  admission_stats=None;role_stats=None
  if meta['runtime_policy']=='hierarchical':
   admissions.sort();assert len(admissions)==18
   assert all(admissions[i][1]<=times[i] for i in range(17))
   assert A[-1,n-1,1]<=admissions[-1][0]
   admission_stats={'epochs':18,'total_ms':sum(b-a for a,b in admissions)/1e6,'median_us':float(np.median([b-a for a,b in admissions]))/1000,'ranges_ns':admissions}
  if dynamic:
   blocks=[]
   for k in range(L):
    physical=base+perms+k;sb=perms+k;ws=sorted(roles[physical]);ss=merge(schedroles[sb]);lr=sorted(loanranges[sb])
    assert len(ws)==len(lr)==17
    assert sms['worker',physical]==sms['scheduler',sb] and len(sms['worker',physical])==1
    assert all(c<=a<=b<=d for (a,b),(c,d) in zip(ws,lr))
    assert all(not (a<d and c<b) for a,b in lr for c,d in ss)
    blocks.append({'physical_block':physical,'logical_worker':base+k,'scheduler_block':sb,'sm_id':next(iter(sms['worker',physical])),'compute_role_calls':len(ws),'worker_ranges_ns':ws,'scheduler_ranges_ns':ss,'loan_ranges_ns':lr})
   active=max_active([x for rows in roles.values() for x in rows]);assert active<=W
   role_stats={'lending_blocks':L,'max_simultaneous_worker_roles':active,'base_worker_blocks':base,'blocks':blocks,'roles_are_disjoint':True}
  span=max(life)-min(life);phase_ms={k:v/W/1e6 for k,v in phase.items()};work=(phase['compute']+phase['communication'])/W
  item={'case':folder.name,'rank':rank,'runtime_policy':meta['runtime_policy'],'workers':W,'scheduler_blocks':S,'physical_blocks':meta['physical_blocks'],'passes':17,'tasks_replayed':17*(n-2),'all_task_counts_types_and_local_release_checks_pass':True,'actor_span_ms':span/1e6,'work_bound_ms':work/1e6,'work_bound_gap_ms':(span-work)/1e6,'phase_ms_per_logical_worker':phase_ms,'unclassified_gap_ms':(span-work)/1e6-sum(v for k,v in phase_ms.items() if k not in ['compute','communication']),'local_unfinished_ms_per_logical_worker':int(localtotals[0])/W/1e6,'local_release_uncertainty_ms_per_logical_worker':int(localtotals[1])/W/1e6,'local_confirmed_ready_poll_ms_per_logical_worker':int(localtotals[2])/W/1e6,'remote_poll_ms_per_logical_worker':int((A[:,remote,3]-A[:,remote,2]).sum())/W/1e6,'hierarchy_admission':admission_stats,'dynamic_roles':role_stats,'scheduler_processing_inclusive_ms_per_warp':scheduler['processing_inclusive']/(4*S)/1e6}
  cached.write_text(json.dumps(item,indent=2)+'\n');result.append(item);print('TRACE_CHECKED',folder.name,rank,'seconds',round(time.monotonic()-tick,1),flush=True)
 summary[folder.name]={'ranks':result}
(root/'profile-analysis-summary.json').write_text(json.dumps(summary,indent=2)+'\n')

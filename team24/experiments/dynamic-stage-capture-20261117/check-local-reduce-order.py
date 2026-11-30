"""Check local input readiness of local reductions in the global task DAG.

Uses symbolic task graphs, no measured times. Adds exact per-worker FIFO edges
for the coordinator-only scheduler: scheduler 0 enqueues BEGIN before each
broadcast, then all 48 scheduler warps round-robin their worker partitions.
An absent path is an ordering hole, not proof that an execution raced.
"""
from pathlib import Path
from collections import Counter,defaultdict
import json,tarfile,argparse
P=Path(__file__).resolve().parent
INVALID=0x7ffffffffffffffe

def partition(n,k,s):
 q,r=divmod(n,k);a=(q+1)*s if s<r else q*s+r
 return a,a+q+(s<r)

def region(x):
 return (x['base_ptr'],x['offset'],tuple(x['dims']),tuple(x['strides']),x['data_type'])

def load(workers):
 if workers==100:
  with tarfile.open(P/'task-graphs-w100.tar.gz') as f:
   return [json.load(f.extractfile(f'task_graph_rank{r}.json')) for r in range(4)]
 return [json.loads((P.parent/'trace-attribution-20261109/graphs'/f'four-long-task_graph_{r}.json').read_text()) for r in range(4)]

def check(W,passes):
 G=load(W);N=len(G[0]['all_tasks']);S=48
 assert all(len(g['all_tasks'])==N for g in G)
 partitioned=[partition(W,S,s) for s in range(S)]
 nextw=[a for a,b in partitioned]
 pairs={};producer_bits={};phase_by={};phasecounts=[]
 for r,g in enumerate(G):
  writers={};phases={}
  for i,t in enumerate(g['all_tasks']):
   if t['task_type']==107:
    k=region(t['inputs'][0]);assert k in writers,(W,r,i,k)
    producer=writers[k]
    if t['trigger_event'] not in phases:phases[t['trigger_event']]=len(phases)
    pairs[r,i]=producer;phase_by[r,i]=phases[t['trigger_event']]
    producer_bits.setdefault((r,producer),len(producer_bits))
   for o in (t['outputs'] or []):writers[region(o)]=i
  phasecounts.append(len(phases))
 assert phasecounts==[72]*4 and len(pairs)==72*64*4
 prod=Counter(t['trigger_event'] for g in G for t in g['all_tasks'][1:])
 summary=[];witnesses=[];borrowed_witnesses=[];missing_by=Counter();missing_pairs_by_pass={}
 for epoch in range(1,passes+1):
  owners={}
  # Control event always handled by scheduler warp 0; its BEGIN consumes a
  # round-robin slot before broadcast dispatch. These queue rotations persist.
  a,b=partitioned[0];begin_worker=nextw[0];nextw[0]=a if begin_worker==b-1 else begin_worker+1
  for sid,(a,b) in enumerate(partitioned):
   for row in range((N-2+W-1)//W):
    for j in range(a,b):
     i=2+row*W+j
     if i>=N:continue
     owners[i]=nextw[sid];nextw[sid]=a if nextw[sid]==b-1 else nextw[sid]+1
  assert len(owners)==N-2
  event_data=defaultdict(int);event_fifo=defaultdict(int);cnt=Counter();last=defaultdict(int);lastid={}
  missing_data=missing_fifo=0;passmissing=[]
  for i in range(1,N):
   for r,g in enumerate(G):
    t=g['all_tasks'][i];d=t['dependent_event'];sig=t['trigger_event'];w=begin_worker if i==1 else owners[i]
    if d==INVALID:md=mf=0
    else:
     assert cnt[d]==prod[d],(W,epoch,r,i,d,cnt[d],prod[d])
     md=event_data[d];mf=event_fifo[d]
    mf|=last[r,w]
    if (r,i) in pairs:
     producer=pairs[r,i];bit=producer_bits[r,producer];data_ok=bool(md&(1<<bit));fifo_ok=bool(mf&(1<<bit))
     missing_data+=not data_ok;missing_fifo+=not fifo_ok
     if not fifo_ok:
      missing_by[r,phase_by[r,i]]+=1;passmissing.append([r,i,producer])
      if len(witnesses)<48 or (owners[producer] >= W-4 and len(borrowed_witnesses)<24):
       witness={'epoch':epoch,'rank':r,'phase':phase_by[r,i],
         'local_producer_task':producer,'local_producer_type':g['all_tasks'][producer]['task_type'],
         'local_producer_worker':owners[producer],'reduction_task':i,'reduction_worker':w,
         'local_input':t['inputs'][0], 'reduction_dependency_event':d,
         'dependency_owner_rank':(d>>32)&0xffff,
         'dependency_producer_tasks':[[rr,j] for rr,gg in enumerate(G) for j,tt in enumerate(gg['all_tasks']) if tt['trigger_event']==d],
         'previous_task_in_reduction_fifo':lastid.get((r,w)),
         'data_ancestor':data_ok,'data_plus_fifo_ancestor':fifo_ok}
       if len(witnesses)<48:witnesses.append(witness)
       if owners[producer]>=W-4 and len(borrowed_witnesses)<24:borrowed_witnesses.append(witness)
    if (r,i) in producer_bits:
     bit=1<<producer_bits[r,i];md|=bit;mf|=bit
    event_data[sig]|=md;event_fifo[sig]|=mf;cnt[sig]+=1
    last[r,w]=mf;lastid[r,w]=i
  summary.append({'epoch':epoch,'checked_local_reductions':len(pairs),
    'missing_local_producer_path_data_only':missing_data,
    'missing_local_producer_path_with_exact_fifo':missing_fifo})
  missing_pairs_by_pass[str(epoch)]=passmissing
  print('workers',W,'epoch',epoch,'missing data/FIFO',missing_data,missing_fifo,flush=True)
 return {'workers':W,'scheduler_blocks':12,'scheduler_warps':48,'task_count_per_rank':N,
   'passes':passes,'scope':'four ranks; all 72 reduction phases x 64 tiles per rank per pass; coordinator-only FIFO',
   'phase_counts_by_rank':phasecounts,'per_pass':summary,'witnesses':witnesses,'borrowed_producer_witnesses':borrowed_witnesses,
   'missing_by_rank_and_phase': [{'rank':r,'phase':phase,'count_over_passes':n} for (r,phase),n in sorted(missing_by.items())],
   'missing_pairs_by_pass':missing_pairs_by_pass}

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--passes',type=int,default=17);ap.add_argument('--workers',type=int,nargs='+',default=[96,100]);args=ap.parse_args()
 rows=[check(w,args.passes) for w in args.workers]
 output={'method':'Global task-data DAG union exact persistent round-robin worker FIFO edges; per-event all-producer completion; no durations or GPU clock comparisons.',
   'limits':'Missing reachability establishes absence of a required ordering guarantee in this model, not an observed read-before-write. FIFO partitions assume coordinator warp 0 owns every BEGIN and dispatch order is unchanged. Previous-pass FIFO edges are omitted because they cannot contain a current-pass producer completion. All reductions read their local input as well as the three remotely signaled contributions.', 'models':rows}
 (P/'local-reduce-order-proof.json').write_text(json.dumps(output,indent=2)+'\n')

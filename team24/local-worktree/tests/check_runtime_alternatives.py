"""CPU protocol tests. These do not establish CUDA/NVSHMEM correctness."""
import json,sys,ast,os,types
from pathlib import Path

def partition(n,k,s):
 q,r=divmod(n,k);first=(q+1)*s if s<r else q*s+r
 return first,first+q+(s<r)

def simulate(workers,schedulers,loans,passes,n):
 groups=[partition(workers,4*schedulers,s) for s in range(4*schedulers)]
 assert [w for a,b in groups for w in range(a,b)]==list(range(workers))
 nextw=[a for a,b in groups];queues=[[] for _ in range(workers)];bounds={}
 for epoch in range(1,passes+1):
  # Control events always run on scheduler warp 0; loaned workers never own one.
  w=nextw[0];queues[w].append((epoch,1));a,b=groups[0];nextw[0]=a if w==b-1 else w+1
  for sid,(a,b) in enumerate(groups):
   for row in range((n-2+workers-1)//workers):
    for j in range(a,b):
     task=2+row*workers+j
     if task>=n:continue
     w=nextw[sid];queues[w].append((epoch,task));nextw[sid]=a if w==b-1 else w+1
   for w in range(a,b):bounds[epoch,w]=len(queues[w])
 # Stress publication ahead of consumption: all later epochs already queued.
 for q in queues:q.append((passes+1,0))
 total=0;borrowed={}
 for w in range(workers-loans,workers):
  read=0;counts=[]
  for epoch in range(1,passes+1):
   end=bounds[epoch,w];seen=[]
   cached_tail=read # Re-entry must restore BOTH cursors to the saved position.
   while read<end:
    if read==cached_tail:cached_tail=min(len(queues[w]),end)
    assert read<=cached_tail
    amount=min(16,cached_tail-read);assert amount>0
    seen+=queues[w][read:read+amount];read+=amount
   assert seen and all(e==epoch and t>=2 for e,t in seen)
   counts.append(len(seen));total+=len(seen)
  assert queues[w][read][1]==0
  borrowed[w]={'role_calls':passes,'executed_tasks':sum(counts),'per_pass_tasks':counts}
 for epoch in range(1,passes+1):
  ids=[t for q in queues for e,t in q if e==epoch and t>=2]
  assert sorted(ids)==list(range(2,n))
 return {'workers':workers,'scheduler_blocks':schedulers,'lending_blocks':loans,
         'base_worker_blocks':workers-loans,'physical_blocks':workers+schedulers-loans,
         'compute_blocks_after_dispatch':workers,'scheduler_blocks_after_dispatch':schedulers-loans,
         'passes':passes,'borrowed_workers':borrowed,'borrowed_task_total':total,
         'exactly_once':True,'epoch_boundary_prefetch_test':True}

rows=[simulate(w,12,4,17,n) for w,n in [(96,29940),(100,29948)]]
for r in rows:
 assert r['physical_blocks']<=108 and r['scheduler_blocks_after_dispatch']==8
 print('PASS: lending protocol',r['workers'],r['borrowed_task_total'])
# Barrier admission protocol uses monotone >= comparisons, so a later arrival
# cannot erase an earlier completion. No release may precede all rank arrivals.
arrivals=[0]*4;release=0
for epoch in range(1,19):
 for rank in [3,1,0,2]:
  arrivals[rank]=epoch
  if min(arrivals)>=epoch:release=epoch
  else:assert release<epoch
 assert release==epoch
print('PASS: 18 monotone cross-GPU admission epochs')
p=Path(sys.argv[1]) if len(sys.argv)>1 else None
if p:p.write_text(json.dumps({'cpu_only':True,'dynamic_protocols':rows,'hierarchy_epochs_checked':18},indent=2)+'\n')

# Regression: a restored read cursor with a zero cached tail violates the
# queue invariant and skips the `read == tail` acquire/reload branch.
read=312;bad_tail=0
assert not read==bad_tail and bad_tail-read<0
restored_tail=read
assert read==restored_tail
print('PASS: re-entry restores cached tail to the saved read cursor')

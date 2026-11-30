from pathlib import Path
import json,tarfile,collections
p=Path(__file__).resolve().parent
with tarfile.open(p.parent/'dynamic-stage-capture-20261117/task-graphs-w100.tar.gz') as f:g=json.load(f.extractfile('task_graph_rank0.json'))
N=len(g['all_tasks']);partials={i for i,t in enumerate(g['all_tasks']) if t['task_type']==110};assert len(partials)==100
q,r=divmod(100,32);groups=[]
for sid in range(32):
 lo=(q+1)*sid if sid<r else q*sid+r;groups.append((lo,lo+q+(sid<r)))
for stable in [False,True]:
 for coordinator in [False,True]:
  nextw=[lo for lo,hi in groups];control=0;old=None
  for epoch in range(1,18):
   begin=nextw[control];lo,hi=groups[control]
   if not stable:nextw[control]=lo if begin==hi-1 else begin+1
   queues=[[] for _ in range(100)];owner={}
   for sid,(lo,hi) in enumerate(groups):
    for base in range(2,N,100):
     for j in range(lo,hi):
      tid=base+j
      if tid>=N:continue
      w=nextw[sid];queues[w].append(tid);owner[tid]=w;nextw[sid]=lo if w==hi-1 else w+1
   assert sorted(t for qs in queues for t in qs)==list(range(2,N))
   assert all(qs==sorted(qs) for qs in queues)
   assert all(sum(t in partials for t in qs)==1 for qs in queues)
   if stable and old is not None:assert old==queues
   old=queues;control=0 if coordinator else owner[N-1]//4
print('PASS: exact-once tasks, FIFO order, all-worker END coverage; stable placement across 17 passes')

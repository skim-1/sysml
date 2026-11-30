"""Compare complete stable-root scheduler queues with the proposed direct plan."""
from pathlib import Path
import json
W,S,N,E=100,32,29948,17
q,rem=divmod(W,S);groups=[]
for sid in range(S):
 lo=(q+1)*sid if sid<rem else q*sid+rem
 groups.append((lo,lo+q+(sid<rem)))
next_worker=[lo for lo,hi in groups];reference=[[] for _ in range(W)];direct=[[] for _ in range(W)]
end_owner=None;roots=[]
for epoch in range(1,E+1):
 # First END is the synthetic initialization event. Subsequent END queue
 # selection follows get_rand_sched_id(actual_final_producer_worker,...).
 sid=0 if epoch==1 else end_owner//((W+S-1)//S)
 root=next_worker[sid];reference[root].append((epoch,1));roots.append(root)
 for sid,(lo,hi) in enumerate(groups):
  for base in range(2,N,W):
   for j in range(lo,hi):
    tid=base+j
    if tid>=N:continue
    worker=next_worker[sid];reference[worker].append((epoch,tid))
    next_worker[sid]=lo if worker==hi-1 else worker+1
    if tid==N-1:end_owner=worker
 # Proposed coordinator includes synthetic-first-root placement, not just
 # ordinary-task row assignment.
 control=0 if epoch==1 else groups[((N-3)%W)//((W+S-1)//S)][0]
 direct[control].append((epoch,1))
 for w in range(W):direct[w].extend((epoch,t) for t in range(2+w,N,W))
for w in range(W):
 reference[w].append((E+1,0));direct[w].append((E+1,0))
 assert reference[w]==direct[w],w
assert roots==[0]+[37]*(E-1)
p=Path(__file__).with_name('control-order-replay.json')
p.write_text(json.dumps(dict(epochs=E,workers=W,ordinary_task_instances=E*(N-2),root_workers=roots,final_end_owner=end_owner,logical_termination_markers=W,per_worker_full_sequence_matches=True,limits='Control/order simulation, not GPU execution or a proof of tensor-buffer lifetime safety. Batch preparation moves from scheduler leader to the assigned root worker after its preceding local tasks.'),indent=2)+'\n')
print('PASS: complete task/root/termination ordering across17epochs and100workers; roots0then37; ENDworker45')

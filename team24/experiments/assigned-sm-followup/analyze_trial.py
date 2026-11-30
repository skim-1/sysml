"""Reconstruct fixed MPK queues; bound readiness using assigned-profiler phases.
No new GPU instrumentation or changes to the assigned profiler library.
"""
import csv,json,bisect,heapq,statistics
from collections import defaultdict,Counter
from pathlib import Path
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('trace',type=Path)
parser.add_argument('--graph',type=Path,required=True)
args=parser.parse_args()
p=args.trace.parent/(args.trace.stem+'-analysis');p.mkdir(exist_ok=True)
rows=list(csv.DictReader(args.trace.open()))
for r in rows:
 for k in ['event_id','event_no','event_type','start_ns','end_ns','duration_ns','block_id','warp_group','sm_id']:r[k]=int(r[k])
graph=json.loads(args.graph.read_text());tasks=graph['all_tasks'];events=graph['all_events'];P=96;S=48
assert Counter(e['event_type'] for e in events)==Counter({900:len(events)-3,903:1,910:1,911:1})
launch=next(e for e in events if e['event_type']==903)
assert (launch['first_task_id'],launch['last_task_id'])==(2,len(tasks))
assert all(101<=t['task_type']<=121 for t in tasks[2:])
starts=sorted((r for r in rows if r['event_no']==29),key=lambda r:r['start_ns']);N=len(starts);assert N>0
origin=min(r['start_ns'] for r in rows if r['event_no'] in (0,4));times=[r['start_ns'] for r in starts]
# Mirror execute_scheduler's persistent next_worker and its BEGIN_TASK_GRAPH
# enqueue, followed by EVENT_LAUNCH_DEPENDENT_TASKS's i/j round-robin loop.
next_worker=[2*i for i in range(S)];expected={}
for iteration,marker in enumerate(starts,1):
 worker=marker['block_id'];sid=worker//2
 assert next_worker[sid]==worker,('begin queue rotation',iteration,sid,worker,next_worker[sid])
 next_worker[sid]=2*sid+(1-worker%2)
 queues=defaultdict(list)
 for sid in range(S):
  for i in range((len(tasks)-2+P-1)//P):
   for j in range(2*sid,2*sid+2):
    task=2+i*P+j
    if task<len(tasks):
     w=next_worker[sid];queues[w].append(task);next_worker[sid]=2*sid+(1-w%2)
 for w in range(P):expected[iteration,w]=queues[w]
# Match per-worker FIFO order, then validate all task types and complete IDs.
by_worker=defaultdict(list)
for r in rows:
 if r['actor']=='worker':by_worker[r['block_id']].append(r)
compute={};worker_waits=[];queue_phases=[]
for worker,rs in by_worker.items():
 rs.sort(key=lambda r:r['event_id']);indices={r['event_id']:i for i,r in enumerate(rs)}
 for iteration in range(1,N+1):
  observed=[r for r in rs if 8<=r['event_no']<=28 and bisect.bisect_right(times,r['start_ns'])==iteration]
  ids=expected[iteration,worker];assert len(observed)==len(ids),('worker count',iteration,worker,len(observed),len(ids))
  for r,task in zip(observed,ids):
   assert r['event_no']+93==tasks[task]['task_type'],('type mismatch',iteration,worker,task)
   idx=indices[r['event_id']];barrier=rs[idx-1] if rs[idx-1]['event_no']==30 else None;before=rs[idx-2] if barrier else rs[idx-1];after=rs[idx+1]
   assert before['event_no']==2 and after['event_no']==3,(worker,task,'phase adjacency')
   assert before['end_ns']<=r['start_ns']<=r['end_ns']<=after['start_ns']<=after['end_ns']
   compute[iteration,task]={**r,'task_id':task,'iteration':iteration,'wait_start':before['start_ns'],'wait_end':before['end_ns'],'signal_start':after['start_ns'],'signal_end':after['end_ns'],'barrier_start':barrier['start_ns'] if barrier else 0,'barrier_end':barrier['end_ns'] if barrier else 0}
   worker_waits.append((before['start_ns'],before['end_ns'],worker,iteration,task))
 queue_phases += [(r['start_ns'],r['end_ns'],worker)for r in rs if r['event_no']==1]
assert len(compute)==N*(len(tasks)-2)
nodes=set(range(2,len(tasks)));producers=defaultdict(list)
for task in nodes:producers[tasks[task]['trigger_event']].append(task)
preds={task:producers.get(tasks[task]['dependent_event'],[]) for task in nodes}
for task in nodes:
 dep=tasks[task]['dependent_event']
 if dep<len(events):assert len(preds[task])==events[dep]['num_triggers'],('producer count',task)
 assert all(parent<task for parent in preds[task])
# If all producer signaling ranges have ended, their release atomics have
# definitely occurred. Max signaling-start is a lower readiness bound.
# Both bound release time; neither is an exact ready timestamp.
cps=[];taskrows=[];iteration_bounds=[]
for iteration in range(1,N+1):
 dp={};prev={}
 actual=[compute[iteration,t] for t in nodes]
 iteration_bounds.append((min(r['start_ns'] for r in actual),max(r['end_ns'] for r in actual)))
 for task in sorted(nodes):
  r=compute[iteration,task];parents=preds[task]
  if parents:
   last=max(parents,key=lambda j:dp[j]);dp[task]=r['duration_ns']+dp[last];prev[task]=last
   lower=max(compute[iteration,j]['signal_start'] for j in parents)
   upper=max(compute[iteration,j]['signal_end'] for j in parents)
   assert r['start_ns']>=lower,('dependency timestamp order',iteration,task)
   r['ready_lower']=lower;r['ready_upper']=upper
   taskrows.append({'iteration':iteration,'task_id':task,'worker':r['block_id'],'task_type':tasks[task]['task_type'],'ready_lower_ns':lower,'ready_upper_ns':upper,'compute_start_ns':r['start_ns'],'compute_end_ns':r['end_ns'],'conservative_ready_to_start_ns':max(0,r['start_ns']-upper),'optimistic_ready_to_start_ns':max(0,r['start_ns']-lower)})
  else:dp[task]=r['duration_ns'];prev[task]=None
 end=max(dp,key=dp.get);path=[];cur=end
 while cur is not None:path.append(cur);cur=prev[cur]
 cps.append({'iteration':iteration,'critical_path_ns':dp[end],'task_ids':path[::-1]})
assert all(a[1]<=b[0] for a,b in zip(iteration_bounds,iteration_bounds[1:]))
# Ready and not-yet-started tasks. Guaranteed interval starts only after every
# producer's signaling end; optimistic starts at last producer signaling start.
blocked_waits=[]
for a,b,w,it,task in worker_waits:
 r=compute[it,task]
 if 'ready_lower' in r and a<min(b,r['ready_lower']):blocked_waits.append((a,min(b,r['ready_lower']),w,it,task))
def sweep(which, definite_blocked=False):
 changes=defaultdict(lambda:[0,0,0])
 for r in taskrows:
  a=r['ready_upper_ns'] if which=='guaranteed' else r['ready_lower_ns'];b=r['compute_start_ns']
  if a<b:changes[a][0]+=1;changes[b][0]-=1
 for a,b,w,it,task in (blocked_waits if definite_blocked else worker_waits):changes[a][1]+=1;changes[b][1]-=1
 for a,b,w in queue_phases:changes[a][2]+=1;changes[b][2]-=1
 state=[0,0,0];last=None;out={'elapsed_with_ready_backlog_and_dependency_wait_ns':0,'dependency_wait_worker_ns_with_ready_backlog':0,'elapsed_with_ready_backlog_and_queue_phase_ns':0,'potential_pairing_worker_ns':0,'max_ready_backlog':0};segments=[]
 for t,delta in sorted(changes.items()):
  if last is not None and t>last and state[0]>0:
   dt=t-last
   if state[1]>0:
    out['elapsed_with_ready_backlog_and_dependency_wait_ns']+=dt
    out['dependency_wait_worker_ns_with_ready_backlog']+=dt*state[1]
    out['potential_pairing_worker_ns']+=dt*min(state[0],state[1])
    segments.append((last,t,*state))
   if state[2]>0:out['elapsed_with_ready_backlog_and_queue_phase_ns']+=dt
  state=[a+b for a,b in zip(state,delta)];assert all(x>=0 for x in state)
  out['max_ready_backlog']=max(out['max_ready_backlog'],state[0]);last=t
 assert state==[0,0,0]
 return out,segments
sure,segments=sweep('guaranteed');optimistic,_=sweep('optimistic')
blocked_sure,blocked_segments=sweep('guaranteed',True)
snapshots=[]
for ms in [15,15.8,16,20]:
 t=origin+round(ms*1e6)
 ready=[r for r in taskrows if r['ready_upper_ns']<=t<r['compute_start_ns']]
 waiting=[(a,b,w,it,task)for a,b,w,it,task in worker_waits if a<=t<b]
 optimistic_ready=[r for r in taskrows if r['ready_lower_ns']<=t<r['compute_start_ns']]
 root_pending=[(it,task) for (it,task),r in compute.items() if not preds[task] and times[it-1]<=t<r['start_ns']]
 snapshots.append({'time_ms':ms,'guaranteed_ready_unstarted_tasks':len(ready),'possibly_ready_unstarted_nonroot_tasks':len(optimistic_ready),'pending_root_tasks_in_released_iteration':root_pending,'waiting_worker_count':len(waiting),'ready_tasks':[(r['iteration'],r['task_id'],r['worker'])for r in ready],'waiting_tasks':[(it,task,w)for a,b,w,it,task in waiting]})
coexist_runs=[]
for a,b,ready,waiting,queue in blocked_segments:
 if coexist_runs and coexist_runs[-1][1]==a:coexist_runs[-1][1]=b
 else:coexist_runs.append([a,b])
run_lengths=sorted(b-a for a,b in coexist_runs)
span=max(r['end_ns'] for r in rows if r['event_no'] in (0,4))-origin
work=sum(r['duration_ns']for r in compute.values())
summary={'method':'Deterministic queue reconstruction from captured MPK source, graph and graph-start worker markers; unmodified assigned-profiler timestamps','validated_compute_tasks':len(compute),'validated_iterations':N,'all_task_types_and_fifo_counts_match':True,'all_dependency_timestamps_ordered':True,'readiness_bound':'Actual dependency release lies between maximum producer signaling-start and maximum producer signaling-end; guaranteed-ready uses the latter. Root tasks excluded from backlog timing.','recorded_span_ms':span/1e6,'work_bound_ms':work/P/1e6,'critical_path_bound_ms':sum(r['critical_path_ns']for r in cps)/1e6,'span_minus_tighter_bound_ms':(span-max(work/P,sum(r['critical_path_ns']for r in cps)))/1e6,'per_iteration_critical_paths':cps,'guaranteed_backlog_overlap':sure,'optimistic_backlog_overlap':optimistic,'guaranteed_backlog_with_definitely_blocked_workers':blocked_sure,'definite_coexistence_runs':{'count':len(run_lengths),'median_ns':statistics.median(run_lengths) if run_lengths else 0,'max_ns':max(run_lengths,default=0),'total_ns':sum(run_lengths)},'snapshots':snapshots,'largest_definite_blocked_segments':sorted([{'start_ms':(a-origin)/1e6,'end_ms':(b-origin)/1e6,'duration_ns':b-a,'ready_tasks':ready,'blocked_workers':waiting}for a,b,ready,waiting,queue in blocked_segments],key=lambda r:r['duration_ns'],reverse=True)[:20],'largest_coexistence_segments':sorted([{'start_ms':(a-origin)/1e6,'end_ms':(b-origin)/1e6,'duration_ns':b-a,'ready_tasks':ready,'waiting_workers':waiting,'queue_workers':queue}for a,b,ready,waiting,queue in segments],key=lambda r:r['duration_ns'],reverse=True)[:20],'limitations':['Task identities reconstructed from deterministic queues, not directly stored in profiler; validity restricted to this captured fixed-policy single-GPU graph.','Dependency polling and thread-0 barrier are separate in this follow-up. Workers remain committed to assigned tasks, not immediately preemptible.','Ready backlog can be assigned to other workers; coexistence motivates a policy experiment, not a measured avoidable delay or promised speedup.','Readiness bounds include completion-signaling instrumentation and enqueue operations; root task dispatch excluded.','Measured task durations are fixed weights for the critical-path bound; no counterfactual execution or scheduler alternative was run.']}
(p/'dependency-analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
with (p/'task-readiness.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(taskrows[0]));w.writeheader();w.writerows(taskrows)
# Additional accounting and same-queue checks follow below.
print('Snapshot summaries',[(r['time_ms'],r['guaranteed_ready_unstarted_tasks'],r['waiting_worker_count'])for r in snapshots])

with (p/'mapped-compute-tasks.csv').open('w',newline='') as f:
 keys=['iteration','task_id','block_id','event_id','event_no','start_ns','end_ns','duration_ns','wait_start','wait_end','signal_start','signal_end']
 w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(compute.values())

# Divide worker-time sums by P to compare with the actor span. All phases
# are disjoint; lifetime and graph markers are excluded from phase sums.
phase_ns=Counter(); transitions=Counter();startup=shutdown=worker_lifetime=0
for worker,rs in by_worker.items():
 life=[r for r in rs if r['event_no']==0];assert len(life)==1
 life=life[0];worker_lifetime+=life['duration_ns']
 phases=sorted([r for r in rs if r['event_type']==0 and r['event_no']!=0],key=lambda r:r['start_ns'])
 assert all(a['end_ns']<=b['start_ns'] for a,b in zip(phases,phases[1:]))
 startup+=phases[0]['start_ns']-life['start_ns'];shutdown+=life['end_ns']-phases[-1]['end_ns']
 for r in phases:
  phase_ns['compute' if 8<=r['event_no']<=28 else r['name']]+=r['duration_ns']
 for a,b in zip(phases,phases[1:]):transitions[a['name']+' -> '+b['name']]+=b['start_ns']-a['end_ns']
residual={'outside_worker_lifetimes':P*span-worker_lifetime,'startup_before_first_phase':startup,'exit_after_last_phase':shutdown,'between_phase_markers':sum(transitions.values())}
assert sum(phase_ns.values())+sum(residual.values())==P*span
summary['normalized_phases_ms']={k:v/P/1e6 for k,v in phase_ns.items()}
summary['normalized_residual_ms']={k:v/P/1e6 for k,v in residual.items()}
summary['largest_transition_gaps_ms']={k:v/P/1e6 for k,v in transitions.most_common(8)}
summary['work_gap_ms']=(span-work/P)/1e6
summary['compute_tasks_per_iteration']=len(tasks)-2
summary['attention_events']=sum(tasks[task]['task_type'] in (103,104,115,116,117)for it,task in compute)
summary['attention_work_ms_per_iteration']=sum(r['duration_ns']for (it,task),r in compute.items()if tasks[task]['task_type'] in (103,104,115,116,117))/N/1e6
# Same-worker queue: a ready later task must overlap another, definitely
# blocked head on its own worker. Global coexistence alone does not prove this.
bw=defaultdict(list)
for a,b,w,it,task in blocked_waits:bw[w].append((a,b,it,task))
for a in bw.values():a.sort()
ends={w:[b for a,b,it,task in rs] for w,rs in bw.items()}
hol=[]
for r in taskrows:
 a=r['ready_upper_ns'];b=r['compute_start_ns'];w=r['worker']
 if a>=b:continue
 bs=bw[w];idx=bisect.bisect_right(ends.get(w,[]),a)
 while idx<len(bs) and bs[idx][0]<b:
  st,en,it,head=bs[idx];lo=max(st,a);hi=min(en,b)
  if lo<hi:
   assert (it,head)!=(r['iteration'],r['task_id'])
   hol.append((lo,hi,w,it,head,r['iteration'],r['task_id']))
  idx+=1
hm=[]
for a,b,*rest in sorted(hol):
 if hm and a<=hm[-1][1]:hm[-1][1]=max(b,hm[-1][1])
 else:hm.append([a,b])
summary['same_queue_definite_head_blocking']={'candidate_intersections':len(hol),'union_wall_time_ns':sum(b-a for a,b in hm),'examples':hol[:10]}
summary['coexistence_units']='Union elapsed wall time; excludes ambiguous readiness windows. Not a speedup upper bound for a changed schedule.'
(p/'dependency-analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:summary[k] for k in ['recorded_span_ms','work_bound_ms','work_gap_ms','critical_path_bound_ms','span_minus_tighter_bound_ms','validated_iterations','normalized_phases_ms','normalized_residual_ms','definite_coexistence_runs','same_queue_definite_head_blocking']},indent=2))

# Broad envelope for possible same-queue blocking: a later task may be ready
# after its lower bound while the head may remain blocked until its upper.
bp=defaultdict(list)
for a,b,w,it,task in worker_waits:
 head=compute[it,task]
 if 'ready_upper' in head and a<min(b,head['ready_upper']):bp[w].append((a,min(b,head['ready_upper']),it,task))
for a in bp.values():a.sort()
ends={w:[b for a,b,it,task in rs]for w,rs in bp.items()};possible=[]
for r in taskrows:
 a=r['ready_lower_ns'];b=r['compute_start_ns'];w=r['worker'];bs=bp[w]
 if a>=b:continue
 idx=bisect.bisect_right(ends.get(w,[]),a)
 while idx<len(bs) and bs[idx][0]<b:
  st,en,it,head=bs[idx];lo=max(st,a);hi=min(en,b)
  if lo<hi and (it,head)!=(r['iteration'],r['task_id']):possible.append((lo,hi,w,it,head,r['iteration'],r['task_id']))
  idx+=1
pm=[]
for a,b,*rest in sorted(possible):
 if pm and a<=pm[-1][1]:pm[-1][1]=max(b,pm[-1][1])
 else:pm.append([a,b])
summary['same_queue_possible_head_blocking']={'candidate_intersections':len(possible),'union_wall_time_ns':sum(b-a for a,b in pm),'examples':possible[:10]}
(p/'dependency-analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Possible same-queue head blocking:',summary['same_queue_possible_head_blocking'])

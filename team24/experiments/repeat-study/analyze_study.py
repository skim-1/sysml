"""Analyze saved CUDA-event trials, Nsight CSV exports, and task-aware MPK CSV."""
import csv, io, json, statistics
from collections import defaultdict, Counter
from pathlib import Path
P=Path(__file__).resolve().parent
report={'measurement_scope':'one A100; one request; 36 prompt tokens plus 3 generated; prefill and decode combined','modes':{}}
all_outputs=[]
for mode in ['baseline','nsight','instrumented']:
 f=P/(mode+'.json')
 if not f.exists():continue
 r=json.loads(f.read_text()); trials=r['benchmark_trials']; samples=[t['gpu_elapsed_ms'] for t in trials if t['measured']]
 all_outputs += [t['token_ids_by_request'] for t in trials]
 report['modes'][mode]={'measured_runs':len(samples),'warmup_runs':sum(not t['measured'] for t in trials),'samples_ms':samples,'mean_ms':statistics.mean(samples),'median_ms':statistics.median(samples),'sample_stdev_ms':statistics.stdev(samples) if len(samples)>1 else None,'min_ms':min(samples),'max_ms':max(samples)}
with (P/'latency-trials.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['mode','trial','gpu_elapsed_ms'])
 for mode,r in report['modes'].items():
  for i,t in enumerate(r['samples_ms']):w.writerow([mode,i,t])
if all_outputs:
 assert all(x==all_outputs[0] and x for x in all_outputs),'Output mismatch'
 report['all_trial_outputs_match']=True;report['token_ids_by_request']=all_outputs[0]
f=P/'nsight-gpu-trace.txt'
if f.exists():
 text=f.read_text();nsrows=list(csv.DictReader(io.StringIO(text[text.index('Start (ns),'):].strip())))
 kernels=defaultdict(list)
 for r in nsrows:kernels[r['Name'].split('(')[0]].append(r)
 report['nsight_gpu_activity_instances']={k:len(v) for k,v in kernels.items()}
 workers=kernels['worker_kernel'];schedulers=kernels['scheduler_kernel']
 assert len(workers)==len(schedulers)==5,report['nsight_gpu_activity_instances']
 paired=[]
 for w,s in zip(workers,schedulers):
  a,b=int(w['Start (ns)']),int(s['Start (ns)']);ae=a+int(w['Duration (ns)']);be=b+int(s['Duration (ns)'])
  paired.append({'worker_ms':(ae-a)/1e6,'scheduler_ms':(be-b)/1e6,'overlap_ms':max(0,min(ae,be)-max(a,b))/1e6})
 report['nsight_trial_pairs']=paired
f=P/'tasks.csv'
if f.exists():
 rows=list(csv.DictReader(f.open()));graph=json.loads((P/'task_graph_0.json').read_text());tasks=graph['all_tasks'];events=graph['all_events']
 origin=int(rows[0]['begin_ts']);bounds=[];compute={};ready={};lanes=defaultdict(list);wait_ns=0;compute_ns=0;typework=Counter()
 for r in rows:
  start=((int(r['begin_ts'])-origin+2**31)%2**32)-2**31;end=start+int(r['duration_ns']);bounds += [start,end]
  kind=int(r['task_type_id']);worker=int(r['block_idx'])
  if worker>=96:continue
  if kind==205:
   wait_ns += end-start;lanes[worker].append((start,end,'wait'))
  if 101<=kind<=121:
   taskid=int(r['task_id']);iteration=int(r['task_iteration']);key=(iteration,taskid)
   assert 0<=taskid<len(tasks) and tasks[taskid]['task_type']==kind,(key,kind)
   assert key not in compute,('duplicate',key)
   compute[key]={'start':start,'end':end,'duration':end-start,'worker':worker};compute_ns+=end-start;typework[r['task_type_name']]+=end-start;lanes[worker].append((start,end,'compute'))
  if kind==206:
   taskid=int(r['task_id']);iteration=int(r['task_iteration']);event=tasks[taskid]['trigger_event'];key=(iteration,event)
   assert key not in ready,('duplicate_ready',key)
   ready[key]=start
 for worker,ints in lanes.items():
  ints.sort();assert all(a[1]<=b[0] for a,b in zip(ints,ints[1:])),('overlapping phases',worker)
 span=max(bounds)-min(bounds);lb=compute_ns/96;gap=span-lb
 assert compute_ns+wait_ns<=96*span
 report['task_trace']={'csv_rows':len(rows),'compute_tasks':len(compute),'iterations':sorted({i for i,t in compute}),'observed_span_ms':span/1e6,'aggregate_compute_ns':compute_ns,'work_over_96_ms':lb/1e6,'gap_ms':gap/1e6,'compute_fraction':compute_ns/(96*span),'aggregate_wait_and_barrier_ns':wait_ns,'wait_and_barrier_over_96_ms':wait_ns/96/1e6,'remaining_unclassified_over_96_ms':(96*span-compute_ns-wait_ns)/96/1e6,'warning':'Wait phase includes polling, barrier, and tracing. Unclassified includes queue idle, bookkeeping, startup/shutdown. Neither is a causal scheduler-overhead estimate.'}
 # All producer counts must agree with the graph before building weighted DAGs.
 nodes={i for i,t in enumerate(tasks) if 101<=t['task_type']<=121};producers=defaultdict(list)
 for i in nodes:producers[tasks[i]['trigger_event']].append(i)
 preds={}
 for i in nodes:
  dep=tasks[i]['dependent_event']
  preds[i]=producers[dep] if dep<len(events) else []
  if dep<len(events):assert len(preds[i])==events[dep]['num_triggers'],('producer count',i)
  assert all(j<i for j in preds[i]),('graph not ordered',i)
 cps=[]
 for iteration in sorted({i for i,t in compute}):
  seen={t for i,t in compute if i==iteration};assert seen==nodes,('incomplete graph iteration',iteration,len(seen),len(nodes))
  dp={};prev={}
  for i in sorted(nodes):
   parent=max(preds[i],key=lambda j:dp[j]) if preds[i] else None
   dp[i]=compute[iteration,i]['duration']+(dp[parent] if parent is not None else 0);prev[i]=parent
  last=max(dp,key=dp.get);path=[];cur=last
  while cur is not None:path.append(cur);cur=prev[cur]
  cps.append({'iteration':iteration,'critical_path_ns':dp[last],'task_ids':path[::-1]})
 # Validate the DAG against actual timestamps, not just static IDs.
 violations=[];iteration_bounds=[]
 for iteration in sorted({i for i,t in compute}):
  actual=[r for (it,i),r in compute.items() if it==iteration]
  iteration_bounds.append((iteration,min(r['start'] for r in actual),max(r['end'] for r in actual)))
  for i in nodes:
   if preds[i]:
    predecessor_end=max(compute[iteration,j]['end'] for j in preds[i])
    if compute[iteration,i]['start']<predecessor_end:violations.append((iteration,i))
 assert not violations,('dependency timestamp violations',violations[:5])
 assert all(a[2]<=b[1] for a,b in zip(iteration_bounds,iteration_bounds[1:])), 'Iterations overlap'
 report['task_trace']['validated_dependency_order']=True
 report['task_trace']['validated_sequential_iterations']=True
 report['task_trace']['per_iteration_critical_paths']=cps
 report['task_trace']['sequential_iteration_critical_path_ms']=sum(x['critical_path_ns'] for x in cps)/1e6
 report['task_trace']['span_minus_dependency_bound_ms']=span/1e6-max(lb/1e6,sum(x['critical_path_ns'] for x in cps)/1e6)
 report['task_trace']['critical_path_assumption']='Graph iterations execute sequentially; measured task durations treated as fixed weights. Instrumented durations can change with contention and are not a proven speedup ceiling.'
 # Ready-to-compute observations may be negative because the atomic signal precedes the recorder marker.
 delays=[]
 for (it,i),r in compute.items():
  dep=tasks[i]['dependent_event']
  if (it,dep) in ready:delays.append(r['start']-ready[it,dep])
 report['task_trace']['ready_to_compute_observations']={'count':len(delays),'negative_count':sum(d<0 for d in delays),'median_ns':statistics.median(delays) if delays else None,'max_ns':max(delays) if delays else None,'warning':'Observed completion marker follows counter update; delay includes scheduling, queueing, and resource availability. It is not pure scheduler latency.'}
 with (P/'compute-by-type.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['task_type','aggregate_compute_ns']);w.writerows(typework.most_common())
 with (P/'worker-phases.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['worker','start_ns','end_ns','phase'])
  for worker,ints in sorted(lanes.items()):
   for a,b,k in ints:w.writerow([worker,a,b,k])
f=P/'torch-reference.json'
if f.exists():
 ref=json.loads(f.read_text());assert [ref['token_ids']]==report['token_ids_by_request']
 report['torch_reference_token_match']=True
 report['torch_reference_scope']='Three greedy output token IDs only; different timing boundaries, no latency comparison.'
f=P/'repeated-nsight.sqlite'
if f.exists():
 import sqlite3
 db=sqlite3.connect(f)
 report['nsight_diagnostic_warnings']=[r[0] for r in db.execute("select d.text from DIAGNOSTIC_EVENT d join ENUM_DIAGNOSTIC_SEVERITY_LEVEL s on d.severity=s.id where s.label='Warning'")]
(P/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='task_trace'},indent=2))
if 'task_trace' in report:print(json.dumps({k:v for k,v in report['task_trace'].items() if k!='per_iteration_critical_paths'},indent=2))

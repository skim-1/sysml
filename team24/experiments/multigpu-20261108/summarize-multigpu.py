"""Summarize rank-local traces without assuming synchronized GPU clocks."""
import csv,json,pathlib,statistics,sys,collections
root=pathlib.Path(sys.argv[1]);result={'scope':'Qwen3-8B, batch 1, four A100s on one NVLink node','cases':{},'limitations':['CUDA 12.9 / GCC 13 / OpenMPI 5 / NVSHMEM 3.5.21 differ from the earlier single-GPU stack. No clean scaling claim against those old timings.','GPU clocks are not assumed synchronized. Actor spans and work bounds are rank-local.','No multi-GPU critical-path bound or causal scheduler-overhead attribution has been established.','Communication-task durations include device-initiated communication and any waiting inside the task.']};trace_rows=[]
def stats(x):return {'mean':statistics.mean(x),'min':min(x),'max':max(x),'sd':statistics.stdev(x) if len(x)>1 else 0,'values':x}
for case in ['short','long']:
 p=root/case;out={}
 for mode in ['baseline','profiled']:
  ranks=[json.loads((p/mode/f'rank{r}.trials.json').read_text()) for r in range(4)]
  measured=[[t for t in r['trials'] if t['measured']] for r in ranks]
  assert all(len(x)==5 for x in measured)
  out[mode+'_rank_max_gpu_ms']=stats([max(measured[r][i]['gpu_elapsed_ms'] for r in range(4)) for i in range(5)])
  out[mode+'_rank_gpu_ms']={str(r):stats([t['gpu_elapsed_ms'] for t in measured[r]]) for r in range(4)}
 for rank in range(4):
  graph=json.loads((p/'profiled'/f'task_graph_{rank}.json').read_text());expected=collections.Counter(t['task_type'] for t in graph['all_tasks'] if t['task_type']>=101)
  assert not (set(expected)-set(range(101,122))-{301,302}),expected
  for trial in range(5):
   stem=p/'profiled'/f'assigned.rank{rank}.trial-{trial:02d}'
   phases=collections.Counter();types=collections.Counter();last={};lo=None;hi=None;iterations=0
   with pathlib.Path(str(stem)+'.csv').open() as f:
    for x in csv.DictReader(f):
     n=int(x['event_no']);a=int(x['start_ns']);b=int(x['end_ns']);worker=int(x['block_id']);typ=int(x['event_type'])
     assert b>=a
     if n in (0,4):lo=a if lo is None else min(lo,a);hi=b if hi is None else max(hi,b)
     if x['actor']!='worker':continue
     if n==29:iterations+=1
     if typ!=0 or n in (0,29):continue
     assert n in (1,2,3,30,31) or 8<=n<=28,n
     assert a>=last.get(worker,a),(rank,trial,worker,n,'overlap');last[worker]=b
     if 8<=n<=28:phases['compute']+=b-a;types[n+93]+=1
     elif n==31:phases['communication_task']+=b-a;types[301]+=1
     else:phases[{1:'queue_load',2:'dependency_poll',3:'completion_signal',30:'block_barrier'}[n]]+=b-a
   expected_counts=collections.Counter({k:v*iterations for k,v in expected.items()})
   assert types==expected_counts,(case,rank,trial,iterations,types,expected_counts)
   span=(hi-lo)/1e6;norm={k:v/96/1e6 for k,v in phases.items()};other=span-sum(norm.values());assert other>=-1e-6
   row={'case':case,'rank':rank,'trial':trial+1,'graph_executions':iterations,'actor_span_ms':span,'task_work_bound_ms':norm['compute']+norm['communication_task'],'span_minus_work_bound_ms':span-norm['compute']-norm['communication_task'],**{k+'_ms_per_worker':v for k,v in norm.items()},'other_ms_per_worker':other}
   trace_rows.append(row)
 out['trace_means_by_rank']={str(r):{k:statistics.mean(x[k] for x in trace_rows if x['case']==case and x['rank']==r) for k in trace_rows[-1] if k not in ('case','rank','trial')} for r in range(4)}
 out['task_work_bound_all_384_workers_ms']=stats([statistics.mean(x['task_work_bound_ms'] for x in trace_rows if x['case']==case and x['trial']==i+1) for i in range(5)])
 out['task_work_bound_max_rank_ms']=stats([max(x['task_work_bound_ms'] for x in trace_rows if x['case']==case and x['trial']==i+1) for i in range(5)])
 control=root/'one-gpu-control'/case
 if (control/'baseline/output.json').exists() and (control/'profiled/output.json').exists():
  for mode in ['baseline','profiled']:
   d=json.loads((control/mode/'rank0.trials.json').read_text());v=[t['gpu_elapsed_ms'] for t in d['trials'] if t['measured']];assert len(v)==5
   out['one_gpu_control_'+mode+'_gpu_ms']=stats(v)
  for mode in ['baseline','profiled']:
   assert json.loads((control/mode/'output.json').read_text())['token_ids']==json.loads((p/mode/'output.json').read_text())['token_ids']
  out['one_to_four_baseline_latency_ratio']=out['one_gpu_control_baseline_gpu_ms']['mean']/out['baseline_rank_max_gpu_ms']['mean']
 result['cases'][case]=out
(root/'multigpu-summary.json').write_text(json.dumps(result,indent=2)+'\n')
with (root/'rank-trial-phase-summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=trace_rows[0]);w.writeheader();w.writerows(trace_rows)
print(json.dumps(result,indent=2))

"""Streaming analysis of the unchanged policy on the 115-token prompt."""
import argparse,csv,json,statistics,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--short',type=Path)
a=p.parse_args();root=a.root
report={'scope':{'model':'Qwen/Qwen3-8B','input_tokens':115,'new_tokens':3,'batch':1,
'max_batched_tokens':8,'gpus':1,'workers':96,'warmup':1,'measured_trials':5,'job':61426003},
'uninstrumented':{},'profiled':{},'policy_changed_since_short_test':False}
ref=None
for policy in ['fifo','ready_priority']:
 data=json.loads((root/'uninstrumented'/policy/'output.json').read_text())
 assert data['prompt_length']==115
 if ref is None:ref=data['token_ids']
 assert data['token_ids']==ref
 measured=[t for t in data['benchmark_trials'] if t['measured']]
 assert len(measured)==5 and all(t['token_ids_by_request']==[ref] for t in measured)
 times=[t['gpu_elapsed_ms'] for t in measured]
 report['uninstrumented'][policy]={'trials_ms':times,'mean_ms':statistics.mean(times),
 'sample_sd_ms':statistics.stdev(times),'min_ms':min(times),'max_ms':max(times)}
base=report['uninstrumented']['fifo']['mean_ms']
for d in report['uninstrumented'].values():d['relative_latency_increase_pct']=100*(d['mean_ms']/base-1)
for policy in ['fifo','ready_priority']:
 folder=root/'profiled'/policy
 graph=json.loads((folder/'compiled/task_graph_rank0.json').read_text())
 compute_per_graph=sum(101<=t['task_type']<=121 for t in graph['all_tasks'])
 data=json.loads((folder/'output.json').read_text())
 assert data['token_ids']==ref
 cuda_times=[t['gpu_elapsed_ms'] for t in data['benchmark_trials'] if t['measured']]
 assert len(cuda_times)==5
 trials=[]
 for trial in range(5):
  tick=time.monotonic()
  validation=json.loads((folder/f'assigned.trial-{trial:02d}.validation.json').read_text())
  assert validation['worker']['num_blocks']==96
  assert all(x['largest_counter']<=x['max_events'] for x in validation.values())
  total=[0]*32; counts=[0]*32; beginnings=[0]*96
  start=[None]*96;end=[None]*96;previous=[None]*96
  with (folder/f'assigned.trial-{trial:02d}.csv').open(newline='') as f:
   rows=csv.reader(f);header=next(rows);col={name:i for i,name in enumerate(header)}
   actor,blockid,eventno,eventtype,loidx,hiidx=(col[k] for k in ['actor','block_id','event_no','event_type','start_ns','end_ns'])
   for row in rows:
    if row[actor]!='worker':continue
    event=int(row[eventno]);block=int(row[blockid]);assert 0<=block<96
    if row[eventtype]!='0':
     if event==29:beginnings[block]+=1
     continue
    lo,hi=int(row[loidx]),int(row[hiidx]);assert hi>=lo
    if event==0:
     assert start[block] is None
     start[block]=lo;end[block]=hi;continue
    assert start[block] is not None and start[block]<=lo<=hi<=end[block]
    if previous[block] is not None:assert lo>=previous[block],(policy,trial,block)
    previous[block]=hi
    total[event]+=hi-lo;counts[event]+=1
  assert all(x is not None for x in start)
  span=(max(end)-min(start))/1e6
  d={'compute':sum(total[8:29])/96/1e6,'dependency_poll':total[2]/96/1e6,
     'ready_selection_and_wait':total[7]/96/1e6,'queue_load':total[1]/96/1e6,
     'completion_signaling':total[3]/96/1e6,'block_barrier':total[30]/96/1e6,
     'communication_task':total[31]/96/1e6}
  d['other']=span-sum(d.values());assert d['other']>=0
  assert sum(counts[8:29]) % compute_per_graph == 0
  passes=sum(counts[8:29])//compute_per_graph
  trials.append({'trial':trial,'actor_span_ms':span,'phase_ms_per_worker':d,
    'request_start_markers_by_worker':beginnings, 'compute_task_ranges':sum(counts[8:29]),
    'compute_tasks_per_static_graph':compute_per_graph,
    'graph_passes_inferred_from_compute_counts':passes})
  print('TRACE_CHECKED',policy,trial,'graph_passes_from_counts',passes,
        'seconds',round(time.monotonic()-tick,2),flush=True)
 report['profiled'][policy]={'cuda_trials_ms':cuda_times,'cuda_mean_ms':statistics.mean(cuda_times),
 'mean_actor_span_ms':statistics.mean(t['actor_span_ms'] for t in trials),
 'mean_phase_ms_per_worker':{k:statistics.mean(t['phase_ms_per_worker'][k] for t in trials) for k in trials[0]['phase_ms_per_worker']},
 'trials':trials}
if a.short:
 short=json.loads(a.short.read_text())
 report['short_prompt_reference']={k:short['uninstrumented'][k] for k in ['fifo','ready_priority']}
 report['short_profile_reference']=short['profiled']
report['correctness']='All generated token IDs match across policies and trials; not full tensor/logit validation.'
report['limits']=['One model, one batch, one GPU; one build per mode/policy; shared-node allocation.',
 'Selection time includes scanning, choosing, necessary input waiting, and backoff.',
 'Producer priorities are local and unweighted; readiness bitmap is a counter-populated cache.',
 'Instrumented and uninstrumented timing are separate experiments.']
(root/'long-analysis.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report['uninstrumented'],indent=2))
for policy,d in report['profiled'].items():print(policy,d['mean_actor_span_ms'],d['mean_phase_ms_per_worker'])

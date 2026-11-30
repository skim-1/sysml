"""Summarize raw assigned-SM-profiler CSVs; worker-time units are explicit."""
import argparse,collections,csv,json,statistics
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('root',type=Path)
a=parser.parse_args(); root=a.root
summary=json.loads((root/'one-gpu-smoke/smoke-summary.json').read_text())
ref=json.loads((root/'one-gpu-smoke/fifo/output.json').read_text())['token_ids']
report={'scope':{'model':'Qwen/Qwen3-8B','gpus':1,'gpu':'A100-SXM4-40GB','batch':1,
'input_tokens':36,'new_tokens':3,'workers':96,'warmup':1,'measured_trials':5,
'node':'nid001941','allocation':'shared GPU','untraced_job':61425109,'profiled_job':61425320},
'correctness':'All measured generated token IDs match FIFO and the saved previous baseline; not a full tensor/logit comparison.',
'uninstrumented':summary,'profiled':{}}
base=summary['fifo']['mean_ms']
for policy,d in summary.items():
 d['sample_sd_ms']=statistics.stdev(d['trials_ms'])
 d['relative_latency_increase_pct']=100*(d['mean_ms']/base-1)
for policy in ['fifo','ready_priority']:
 folder=root/'one-gpu-profiled'/policy
 data=json.loads((folder/'output.json').read_text())
 assert data['token_ids']==ref
 times=[t['gpu_elapsed_ms'] for t in data['benchmark_trials'] if t['measured']]
 assert len(times)==5
 trials=[]
 for i in range(5):
  validation=json.loads((folder/f'assigned.trial-{i:02d}.validation.json').read_text())
  assert validation['worker']['num_blocks']==96
  assert all(d['largest_counter']<=d['max_events'] for d in validation.values())
  totals=collections.defaultdict(int); blocks=collections.defaultdict(list); lifetime={}
  with (folder/f'assigned.trial-{i:02d}.csv').open(newline='') as stream:
   for row in csv.DictReader(stream):
    if row['actor']!='worker' or int(row['event_type'])!=0:continue
    lo,hi=int(row['start_ns']),int(row['end_ns']); assert hi>=lo
    block=int(row['block_id']); event=int(row['event_no'])
    if event==0:
     assert block not in lifetime
     lifetime[block]=(lo,hi)
     continue
    blocks[block].append((lo,hi,event))
    if event==1:phase='queue_load'
    elif event==2:phase='dependency_poll'
    elif event==3:phase='completion_signaling'
    elif event==7:phase='ready_selection_and_wait'
    elif 8<=event<=28:phase='compute'
    elif event==30:phase='block_barrier'
    elif event==31:phase='communication_task'
    else:raise AssertionError(f'unclassified worker event {event}')
    totals[phase]+=hi-lo
  assert set(lifetime)==set(range(96))
  for block,events in blocks.items():
   events.sort()
   for left,right in zip(events,events[1:]):
    assert left[1]<=right[0],(policy,i,block,left,right)
   assert all(lifetime[block][0]<=lo<=hi<=lifetime[block][1] for lo,hi,_ in events)
  span=(max(hi for _,hi in lifetime.values())-min(lo for lo,_ in lifetime.values()))/1e6
  phases={k:v/96/1e6 for k,v in totals.items()}
  phases['other']=span-sum(phases.values()); assert phases['other']>=0
  trials.append({'trial':i,'actor_span_ms':span,'phase_ms_per_worker':phases})
 keys=sorted(set(k for t in trials for k in t['phase_ms_per_worker']))
 report['profiled'][policy]={'cuda_trials_ms':times,'cuda_mean_ms':statistics.mean(times),
 'mean_actor_span_ms':statistics.mean(t['actor_span_ms'] for t in trials),
 'mean_phase_ms_per_worker':{k:statistics.mean(t['phase_ms_per_worker'].get(k,0) for t in trials) for k in keys},
 'trials':trials,'trace_checks':'all five exports present; counters within capacity; 96 lifetimes; worker phases nonoverlapping and contained'}
report['limitations']=['One model, one short prompt, batch 1, one GPU, five consecutive trials in one build per policy.',
 'Shared-node allocation; this is an initial regression test, not a broad performance study.',
 'Selection phase contains readiness waiting/backoff as well as selection work.',
 'Instrumented timing is not directly interchangeable with uninstrumented timing.',
 'Readiness bitmap is a local cache; blocked candidates still require counter scans.',
 'Producer priorities use local unweighted dependency chains, not a global critical path.']
(root/'gpu-analysis.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['scope','uninstrumented']},indent=2))
for policy,data in report['profiled'].items():
 print(policy,'actor span',data['mean_actor_span_ms'],'phases',data['mean_phase_ms_per_worker'])

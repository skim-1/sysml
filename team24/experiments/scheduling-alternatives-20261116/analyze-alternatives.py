"""Uninstrumented comparisons and assigned-profiler phase diagnostics."""
import argparse,csv,json,statistics,time,collections,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
initial=json.loads((root/'alternatives-summary.json').read_text());repeat=json.loads((root/'repeat-summary.json').read_text())
ref=initial['4g-fifo-w96-s12']['tokens']
def trials(folder,expected):
 values=[]
 for rank in range(4):
  rows=[x for x in json.loads((folder/f'rank{rank}.trials.json').read_text())['trials'] if x['measured']]
  assert len(rows)==expected and all(x['token_ids_by_request']==[ref] for x in rows)
  values.append([x['gpu_elapsed_ms'] for x in rows])
 return [max(x[i] for x in values) for i in range(expected)]
countblocks={};pooled=collections.defaultdict(list)
for folder in sorted((root/'resource-count-repeats').iterdir()):
 values=trials(folder,10);data=json.loads((folder/'output.json').read_text());s=data['num_scheduler_blocks']
 countblocks[folder.name]={'scheduler_blocks':s,'workers':96,'trials_max_rank_ms':values,'mean_ms':statistics.mean(values),'all_tokens_match':True}
 pooled[s].extend(values)
countgroups={str(k):{'mean_ms':statistics.mean(v),'trials_ms':v,'measured_trials':len(v),'process_blocks':2} for k,v in pooled.items()}
countchange=100*(countgroups['8']['mean_ms']/countgroups['12']['mean_ms']-1)
repgroup=collections.defaultdict(list)
for key,v in repeat.items():
 label='baseline' if 'w96-s12' in key else 'static_redistribution'
 repgroup[label].extend(v['trials_max_rank_ms'])
redist={k:statistics.mean(v) for k,v in repgroup.items()}
report={'scope':{'model':'Qwen/Qwen3-8B','input_tokens':115,'output_tokens':3,'batch':1,'initial_job':61437056,'diagnostic_job':61438150},
'initial':initial,'static_redistribution_repeats':repeat,'static_redistribution_means_ms':redist,
'static_redistribution_latency_change_pct':100*(redist['static_redistribution']/redist['baseline']-1),
'fixed_worker_repeat_blocks':countblocks,'fixed_worker_means':countgroups,'fixed_worker_latency_change_pct':countchange,
'profiled':{},'graph_comparisons':{},
'limitations':['The first four-GPU pilot baseline has a slow first measured trial; every trial is retained.',
 'Published bitmap changes local readiness publication and worker-local ready-first selection; remote dependencies still use existing counters/NVSHMEM.',
 'Published bitmap is single-request offline only, with an epoch-specific bit page and one selected-task acquire check retained.',
 'Static scheduler-count tuning is not dynamic SM role reassignment.',
 '100-worker redistribution changes LM-head and sampling tiling and cannot isolate scheduler-resource effects.',
 'Timing statistic is maximum CUDA-event duration over ranks per paired trial, not subtraction of unaligned GPU clocks.',
 'Repeated trials are from two process blocks per setting in one allocation, not a multi-node reproducibility study.',
 'Generated token agreement is not full numerical or concurrency correctness validation.']}
cache=root/'phase-analysis-cache';cache.mkdir(exist_ok=True)
for name in ['baseline','published-bitmap','fewer-schedulers','static-redistribution']:
 folder=root/'profiled-complete'/name;data=json.loads((folder/'output.json').read_text())
 workers=data['num_workers'];sb=data['num_scheduler_blocks'];values=trials(folder,2);rankresults=[]
 for rank in range(4):
  for trial in range(2):
   resultfile=cache/f'{name}-r{rank}-t{trial}.json'
   if resultfile.exists():rankresults.append(json.loads(resultfile.read_text()));continue
   tick=time.monotonic();valid=json.loads((folder/f'assigned.rank{rank}.trial-{trial:02d}.validation.json').read_text())
   assert valid['worker']['num_blocks']==workers
   assert all(v['largest_counter']<=v['max_events'] for v in valid.values())
   totals=[0]*32;start=[None]*workers;end=[None]*workers;last=[None]*workers;slife={};sproc=squeue=0
   with (folder/f'assigned.rank{rank}.trial-{trial:02d}.csv').open(newline='') as f:
    reader=csv.reader(f);h=next(reader);c={k:h.index(k) for k in h}
    ac,bi,ei,et,loi,hii,wi=[c[k] for k in ['actor','block_id','event_no','event_type','start_ns','end_ns','warp_group']]
    for row in reader:
     if row[et]!='0':continue
     event=int(row[ei]);lo=int(row[loi]);hi=int(row[hii]);assert hi>=lo
     if row[ac]=='scheduler':
      if event==4:slife[int(row[bi]),int(row[wi])]=hi-lo
      elif event==5:squeue+=hi-lo
      elif event==6:sproc+=hi-lo
      continue
     if row[ac]!='worker':continue
     b=int(row[bi]);assert 0<=b<workers
     if event==0:
      assert start[b] is None;start[b]=lo;end[b]=hi;continue
     assert start[b] is not None and start[b]<=lo<=hi<=end[b]
     assert last[b] is None or last[b]<=lo
     last[b]=hi;totals[event]+=hi-lo
   assert all(x is not None for x in start)
   assert len(slife)==sb*4,(name,rank,len(slife),sb)
   span=(max(end)-min(start))/1e6
   phase={'compute':sum(totals[8:29])/workers/1e6,'communication_task':totals[31]/workers/1e6,
    'dependency_poll':totals[2]/workers/1e6,'ready_selection_wait':totals[7]/workers/1e6,
    'signaling':totals[3]/workers/1e6,'queue_load':totals[1]/workers/1e6,'barrier':totals[30]/workers/1e6}
   phase['other']=span-sum(phase.values());assert phase['other']>=0
   result={'rank':rank,'trial':trial,'span_ms':span,'phase_ms_per_worker':phase,
    'scheduler_processing_fraction':sproc/sum(slife.values()),'scheduler_queue_fraction':squeue/sum(slife.values())}
   resultfile.write_text(json.dumps(result,indent=2)+'\n');rankresults.append(result)
   print('TRACE_CHECKED',name,rank,trial,'seconds',round(time.monotonic()-tick,2),flush=True)
 report['profiled'][name]={'workers':workers,'scheduler_blocks':sb,'cuda_max_rank_trials_ms':values,
 'mean_cuda_max_rank_ms':statistics.mean(values),'mean_rank_span_ms':statistics.mean(v['span_ms'] for v in rankresults),
 'phase_ms_per_worker':{k:statistics.mean(v['phase_ms_per_worker'][k] for v in rankresults) for k in rankresults[0]['phase_ms_per_worker']},
 'scheduler_processing_fraction':statistics.mean(v['scheduler_processing_fraction'] for v in rankresults),'ranks_trials':rankresults}
for name in ['4g-fifo-w96-s12','4g-fifo-w96-s8','4g-fifo-w96-s4','4g-fifo-w96-s2','4g-fifo-w100-s8','4g-bitmap-w96-s12']:
 g=json.loads((root/name/'compiled/task_graph_rank0.json').read_text())
 structure=[(x['task_type'],x['dependent_event'],x['trigger_event']) for x in g['all_tasks']]
 report['graph_comparisons'][name]={'tasks':len(g['all_tasks']),'structure_sha256':hashlib.sha256(json.dumps(structure).encode()).hexdigest()}
assert len({v['structure_sha256'] for k,v in report['graph_comparisons'].items() if 'w96' in k})==1
(root/'alternatives-analysis.json').write_text(json.dumps(report,indent=2)+'\n')
print('FIXED_WORKER_REPEAT_CHANGE_PCT',countchange)
print('REDISTRIBUTION_REPEAT_CHANGE_PCT',report['static_redistribution_latency_change_pct'])
for name,v in report['profiled'].items():print('PROFILE',name,v['phase_ms_per_worker'])

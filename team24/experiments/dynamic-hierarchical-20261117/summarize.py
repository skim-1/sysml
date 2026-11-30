from pathlib import Path
import json,sys,statistics,argparse
parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--list',choices=['forward','reverse']);args=parser.parse_args();root=args.root
reference=json.loads((root/'compile-fifo-w96-s12/output.json').read_text())['token_ids'];protocols={x['workers']:x for x in json.loads((root/'cpu-protocol-checks.json').read_text())['dynamic_protocols']};summary={}
for folder in sorted(root.iterdir()):
 if not folder.is_dir() or not (folder/'exit-code.txt').exists():continue
 code=int((folder/'exit-code.txt').read_text());row={'exit_code':code,'valid':False};summary[folder.name]=row
 if code:continue
 try:
  output=json.loads((folder/'output.json').read_text());policy=output['runtime_policy'];workers=output['num_workers'];metrics=[];counter_validation=[]
  for rank in range(4):
   data=json.loads((folder/f'rank{rank}.trials.json').read_text());alltrials=data['trials'];trials=[t for t in alltrials if t['measured']]
   assert trials and all(t['token_ids_by_request']==[reference] for t in alltrials),f'rank {rank} output mismatch'
   for t in alltrials:
    stats=t.get('runtime_stats',{})
    if policy=='dynamic':
     values=stats['dynamic_worker_role_and_task_counts'];assert len(values)==2*workers
     expected=protocols[workers]['borrowed_workers'];base=workers-4
     assert all(x==0 for x in values[:2*base])
     for worker in range(base,workers):
      e=expected[str(worker)];assert values[2*worker]==e['role_calls'] and values[2*worker+1]==e['executed_tasks'],(rank,worker,values[2*worker:2*worker+2],e)
    elif policy=='hierarchical':assert stats['hierarchy_admissions_and_last_epoch']==[18,18]
   counter_validation.append(True);metrics.append([t['gpu_elapsed_ms'] for t in trials])
  values=[max(x[i] for x in metrics) for i in range(len(metrics[0]))]
  row.update(valid=True,runtime_policy=policy,workers=workers,scheduler_blocks=output['num_scheduler_blocks'],physical_blocks=output['physical_blocks'],trials_max_rank_ms=values,mean_ms=statistics.mean(values),min_ms=min(values),max_ms=max(values),all_tokens_match=True,protocol_counters_pass=True)
  if folder.name.startswith('profile-'):
   for rank in range(4):assert (folder/f'assigned.rank{rank}.trial-00.validation.json').exists()
   row['profiler_exports_present']=True
 except Exception as error:row['validation_error']=repr(error);row['valid']=False
(root/'summary.json').write_text(json.dumps({'reference_tokens':reference,'cases':summary},indent=2)+'\n')
if args.list:
 eligible=[(v['runtime_policy'],v['workers'],v['scheduler_blocks']) for k,v in summary.items() if k.startswith('compile-') and v['valid']]
 eligible.sort(key=lambda x:(x[0]!='fifo',x[0],x[1],x[2]))
 if args.list=='reverse':eligible.reverse()
 for policy,workers,schedulers in eligible:print(policy,workers,schedulers)
else:print('VALIDATED_CASES',json.dumps(summary),flush=True)

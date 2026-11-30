"""Reuse audited FIFO replay/compute DP, deliberately omit signaling-readiness inference.
Release-store completion markers are issue timestamps, not visibility bounds.
"""
from pathlib import Path
from collections import Counter,defaultdict
import ast,csv,json,sys
import numpy as np
p=Path(sys.argv[1]);self_test='--self-test' in sys.argv[2:];source=p/'analyze-wait-causes.py'
tree=ast.parse(source.read_text());prefix=[]
for node in tree.body:
 if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef)):prefix.append(node)
 elif isinstance(node,ast.Assign) and all(isinstance(t,ast.Name) and t.id in ['ROOT','INVALID','TAG'] for t in node.targets):prefix.append(node)
ns={};exec(compile(ast.Module(body=prefix,type_ignores=[]),str(source),'exec'),ns)
replay=ns['replay'];bound=ns['dependency_bound'];event_key=ns['event_key'];INVALID=ns['INVALID']
reports=[]
for folder in sorted(p.glob('profile-*')):
 if not(folder/'output.json').exists():continue
 metadata=json.loads((folder/'compiled/kernel_metadata_rank0.json').read_text());W=metadata['num_workers']
 graphs=[json.loads((folder/'compiled'/f'task_graph_rank{r}.json').read_text()) for r in range(4)];N=len(graphs[0]['all_tasks'])
 timing=[];owners=[];spans=[];passes=[]
 for rank in range(4):
  t,o,s,e=replay(folder,rank,graphs[rank],metadata);timing.append(t);owners.append(o);spans.append(s);passes.append(e)
  print('COMPUTE_REPLAY',folder.name,rank,e,flush=True)
 assert len(set(passes))==1;E=passes[0];auxiliary=[{} for _ in range(4)];producers=defaultdict(list)
 for rank,graph in enumerate(graphs):
  writers={}
  for tid,task in enumerate(graph['all_tasks'][1:],1):
   if task['task_type']==107:
    inp=task['inputs'][0];auxiliary[rank][tid]=writers[inp['base_ptr'],inp['offset']]
   if task['task_type']!=301:
    for out in task['outputs'] or []:writers[out['base_ptr'],out['offset']]=task['trigger_event']
   if task['trigger_event']!=INVALID:producers[event_key(task['trigger_event'])].append((rank,tid))
 for key,group in producers.items():assert len(group)==graphs[key[0]]['all_events'][key[1]]['num_triggers']
 global_best,pred,finish,causes=bound(graphs,timing,owners,auxiliary,W)
 queue_best,qpred,qfinish,qcauses=bound(graphs,timing,owners,auxiliary,W,queued=True)
 assert queue_best[0]>=global_best[0]
 paths={}
 for label,best,pre,why in [('global',global_best,pred,causes),('fifo',queue_best,qpred,qcauses)]:
  path=[];node=best[1];weight=0
  while node>=0:
   er,offset=divmod(node,N-2);epoch,rank=divmod(er,4);tid=offset+2;duration=int(timing[rank][6,epoch,tid]);weight+=duration
   path.append(dict(epoch=epoch+1,rank=rank,task_id=tid,task_type=graphs[rank]['all_tasks'][tid]['task_type'],worker=int(owners[rank][epoch,tid]),duration_us=duration/1000,predecessor_cause=['iteration boundary','declared dependency','local reduction guard','fixed-worker FIFO'][int(why[node])]))
   node=int(pre[node]);assert len(path)<=len(pre)
  assert weight==best[0];path.reverse();paths[label]=path
  if self_test:continue
  with (folder/f'{label}-chain-tasks.csv').open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(path[0]));writer.writeheader();writer.writerows(path)
 durations=[int(t[6,:,2:].sum()) for t in timing]
 reports.append(dict(case=folder.name,workers_per_gpu=W,passes=E,mapped_tasks=len(pred),maximum_rank_actor_span_ms=max(spans)/1e6,per_rank_work_bounds_ms=[v/W/1e6 for v in durations],pooled_work_bound_ms=sum(durations)/(4*W)/1e6,cross_gpu_dependency_chain_bound_ms=global_best[0]/1e6,fixed_queue_chain_bound_ms=queue_best[0]/1e6,additional_bound_from_fixed_queues_ms=(queue_best[0]-global_best[0])/1e6,chain_task_count=len(paths['global']),fifo_chain_task_count=len(paths['fifo']),chain_compute_ms_by_task_type=dict(Counter({k:sum(r['duration_us']/1000 for r in paths['global'] if r['task_type']==k) for k in set(r['task_type'] for r in paths['global'])})),limits=['Measured compute-task durations only; signaling, transport and dispatch relaxed to zero.','No global absolute clock alignment.','Release-store signal end marks issue, not a proven visibility upper bound. Readiness/detection-latency attribution intentionally omitted.']))
if self_test:
 old={r['case']:r for r in json.loads((p/'wait-causes-and-global-bounds.json').read_text())}
 for r in reports:
  for k in ['cross_gpu_dependency_chain_bound_ms','fixed_queue_chain_bound_ms','maximum_rank_actor_span_ms']:assert r[k]==old[r['case']][k],(r['case'],k)
 print('SELF_TEST_PASS: same replay and compute/FIFO bounds as the earlier full analyzer')
else:
 (p/'wait-causes-and-global-bounds.json').write_text(json.dumps(reports,indent=2)+'\n');print(json.dumps(reports,indent=2))

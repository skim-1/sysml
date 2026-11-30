"""Attribute recorded task code and preceding polls, without claiming wire time."""
from pathlib import Path
import tarfile,csv,io,collections,json,statistics,re
P=Path(__file__).resolve().parent;rows=[]
with tarfile.open(P/'multigpu-20261108-01-evidence.tar.gz','r|gz')as tar:
 for m in tar:
  match=re.search(r'/(short|long)/profiled/assigned\.rank([0-3])\.trial-(0[0-4])\.csv$',m.name)
  if not match:continue
  case,rank,trial=match.groups();c=collections.Counter();pending={};iters=0
  reader=csv.reader(line.decode('utf8')for line in tar.extractfile(m));h=next(reader);idx={n:h.index(n)for n in ['actor','block_id','event_no','event_type','duration_ns']}
  for r in reader:
   n=int(r[idx['event_no']]);d=int(r[idx['duration_ns']]);actor=r[idx['actor']]
   if actor=='scheduler':
    if n==5:c['scheduler_queue_ns']+=d
    if n==6:c['scheduler_processing_ns']+=d
    continue
   if actor!='worker':continue
   w=int(r[idx['block_id']])
   if n==29:iters+=1
   if int(r[idx['event_type']])!=0:continue
   if n==2:
    assert w not in pending,(m.name,w,'unconsumed poll');pending[w]=d;c['all_poll_ns']+=d
   elif 8<=n<=28 or n==31:
    assert w in pending,(m.name,w,n)
    wait=pending.pop(w)
    if n==31:c['send_ns']+=d;c['send_count']+=1;c['poll_before_send_ns']+=wait
    elif n==14:c['reduce_ns']+=d;c['reduce_count']+=1;c['poll_before_reduce_ns']+=wait
    else:c['other_compute_ns']+=d;c['poll_before_other_compute_ns']+=wait
   elif n==3 and w in pending:c['poll_before_graph_control_ns']+=pending.pop(w)
  c['poll_before_graph_control_ns']+=sum(pending.values())
  assert c['all_poll_ns']==sum(c[k]for k in ['poll_before_send_ns','poll_before_reduce_ns','poll_before_other_compute_ns','poll_before_graph_control_ns'])
  assert c['send_count']==13824*iters and c['reduce_count']==4608*iters,(m.name,iters,c)
  row={'case':case,'rank':int(rank),'trial':int(trial)+1,'graph_executions':iters,**c};rows.append(row)
  print(case,rank,trial,'validated',flush=True)
assert len(rows)==40,len(rows)
out={'method':'Task-type markers identify send (301/event31) and local reduction (107/event14). Each compute range is paired with the immediately preceding dependency poll on that worker. All poll time reconciles. No cross-GPU timestamp subtraction.','cases':{}}
for case in ['short','long']:
 rs=[r for r in rows if r['case']==case];v={k:statistics.mean(r[k]for r in rs)for k in rs[0]if k not in ['case','rank','trial']}
 v['mean_worker_ms']={k.removesuffix('_ns'):v[k]/96/1e6 for k in v if k.endswith('_ns')and not k.startswith('scheduler')}
 v['send_ms_per_worker_per_graph']=v['send_ns']/96/1e6/v['graph_executions']
 v['reduce_ms_per_worker_per_graph']=v['reduce_ns']/96/1e6/v['graph_executions']
 v['send_task_mean_us']=v['send_ns']/v['send_count']/1e3
 v['reduce_task_mean_us']=v['reduce_ns']/v['reduce_count']/1e3
 v['scheduler_processing_ms_per_warp']=v['scheduler_processing_ns']/48/1e6
 v['scheduler_queue_ms_per_warp']=v['scheduler_queue_ns']/48/1e6
 v['poll_before_reduce_fraction']=v['poll_before_reduce_ns']/v['all_poll_ns']
 out['cases'][case]=v
out['long_over_short_send_time']=out['cases']['long']['send_ns']/out['cases']['short']['send_ns']
out['long_over_short_send_time_per_graph']=out['cases']['long']['send_ms_per_worker_per_graph']/out['cases']['short']['send_ms_per_worker_per_graph']
out['limitations']=['Send task time includes put operations, quiet/completion handling and signaling. It is not pure NVLink wire time.','Polling before a local reduction combines remote producer progress, transfer, signaling and detection delay. It is not entirely caused by the network.','Local reduction timing includes its nvshmem_quiet call and arithmetic.','One-GPU graphs have zero task301 and task107. A percentage increase from that zero baseline is undefined.','Summed worker times overlap across workers and GPUs and cannot be subtracted from invocation latency.']
(P/'communication-analysis.json').write_text(json.dumps(out,indent=2)+'\n')
with (P/'communication-rank-trials.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(json.dumps(out,indent=2),flush=True)

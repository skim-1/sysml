from pathlib import Path
import json,sys,numpy as np
P=Path(sys.argv[1]);REF=[151667,198,32313]
def resolve(folder,t,name):
 p=Path(t['snapshots'][name]);return p if p.exists() else folder/'snapshots'/p.name
def bf(p):return (np.fromfile(p,np.uint16).astype(np.uint32)<<16).view(np.float32)
cache={}
def expected_owner(W,S,N,epochs,policy):
 key=W,S,N,epochs,policy
 if key in cache:return cache[key]
 a=np.zeros((epochs,N),np.uint32);groups=[];q,r=divmod(W,S*4)
 for sid in range(S*4):
  lo=(q+1)*sid if sid<r else q*sid+r;groups.append((lo,lo+q+(sid<r)))
 nextw=[lo for lo,hi in groups]; control_sid=0
 for epoch in range(1,epochs):
  a[epoch,1]=nextw[control_sid]+1;lo,hi=groups[control_sid];nextw[control_sid]=lo if nextw[control_sid]==hi-1 else nextw[control_sid]+1
  for sid,(lo,hi) in enumerate(groups):
   for row in range((N-2+W-1)//W):
    for j in range(lo,hi):
     task=2+row*W+j
     if task>=N:continue
     a[epoch,task]=nextw[sid]+1;nextw[sid]=lo if nextw[sid]==hi-1 else nextw[sid]+1
  if policy=="fifo":control_sid=int(a[epoch,N-1]-1)//((W+S*4-1)//(S*4))
 cache[key]=a;return a
base=P/'1-fifo-w100-b1';gold={};rows=[];statuses=[]
if (base/'output.json').exists():
 for rank in range(4):
  t=json.loads((base/f'rank{rank}.trials.json').read_text())['trials'][0]
  gold[rank]=bf(resolve(base,t,'rmsnorm_out'))
for folder in sorted(P.iterdir()):
 if not folder.is_dir():continue
 code=folder/'exit-code.txt'
 if code.exists():statuses.append({'case':folder.name,'exit_code':int(code.read_text())})
 if not (folder/'output.json').exists():continue
 meta=json.loads((folder/'output.json').read_text());W=meta['num_workers'];S=meta['num_scheduler_blocks']
 for rank in range(4):
  g=json.loads((folder/'compiled'/f'task_graph_rank{rank}.json').read_text());N=len(g['all_tasks']);root=g['all_tasks'][1]['trigger_event']&0xffffffff
  trials=json.loads((folder/f'rank{rank}.trials.json').read_text())['trials']
  for i,t in enumerate(trials):
   counts=np.fromfile(resolve(folder,t,'__task_counts'),np.uint32).reshape(-1,N)
   owners=np.fromfile(resolve(folder,t,'__task_workers'),np.uint32).reshape(-1,N)
   passes=int(np.fromfile(resolve(folder,t,'__event_counters'),np.uint64)[root]);ex=np.zeros_like(counts);ex[1:passes+1,1:]=1
   eo=expected_owner(W,S,N,passes+1,meta["runtime_policy"]);owner_bad=(owners[:passes+1]!=eo)
   tokens=t['token_ids_by_request'][0]
   row={'case':folder.name,'rank':rank,'trial':i,'passes':passes,'tokens':tokens,'tokens_match_fifo':tokens==REF,'task_count_mismatches':int((counts!=ex).sum()),'worker_assignment_mismatches':int(owner_bad.sum()),'unexpected_later_worker_records':int(np.count_nonzero(owners[passes+1:]))}
   if row['task_count_mismatches']:
    row['first_bad_counts']=[{'epoch':int(e),'task':int(k),'observed':int(counts[e,k]),'expected':int(ex[e,k])} for e,k in np.argwhere(counts!=ex)[:10]]
   if owner_bad.any():row['first_bad_owners']=[{'epoch':int(e),'task':int(k),'observed_worker_plus_one':int(owners[e,k]),'expected_worker_plus_one':int(eo[e,k])} for e,k in np.argwhere(owner_bad)[:10]]
   if tokens[:2]==REF[:2] and passes==17 and rank in gold:
    x=bf(resolve(folder,t,'rmsnorm_out'));row['final_rmsnorm_mismatching_elements']=int((x[:4096]!=gold[rank][:4096]).sum())
   rows.append(row)
summary={}
for case in sorted({r['case'] for r in rows}):
 rr=[r for r in rows if r['case']==case];summary[case]={'invocations':len({r['trial'] for r in rr}),'incorrect_token_invocations':len({r['trial'] for r in rr if not r['tokens_match_fifo']}),'rank_trials':len(rr),'rank_trials_with_bad_task_counts':sum(r['task_count_mismatches']>0 for r in rr),'rank_trials_with_wrong_workers':sum(r['worker_assignment_mismatches']>0 or r['unexpected_later_worker_records']>0 for r in rr),'same_prefix_rank_trials_with_different_final_rmsnorm':sum(r.get('final_rmsnorm_mismatching_elements',0)>0 for r in rr)}
out={'reference_tokens':REF,'statuses':statuses,'summary':summary,'rank_trials':rows,'limit':'Descriptor guards trap on mismatch; diagnostic instrumentation changes timing. No speed measurements.'}
(P/'task-ledger-analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'statuses':statuses,'summary':summary},indent=2))

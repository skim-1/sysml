from pathlib import Path
import json,numpy as np
P=Path(__file__).resolve().parent
model=P.parent/'producer-chain-20261116/analyze-producer-chains.py';ns={'__file__':str(model)}
exec(compile(model.read_text().split('alltrials=[]')[0],str(model),'exec'),ns)
stage=ns['stage'];names=ns['STAGES'];out={}
for policy in ['fifo','static_control','static_critical']:
 A=[np.load(P/'profile-analysis'/f'{policy}-r{r}-mapped.npz')['tasks'] for r in range(4)]
 D=np.stack([a[:,:,1]-a[:,:,0] for a in A],axis=1);chain=ns['chain_model'](D)
 row={'relaxed_measured_duration_chain_ms':chain/1e6,'stages':{}}
 for k,name in enumerate(names):
  durations=[];poll=[];starts=[]
  for r,a in enumerate(A):
   tids=np.where(stage[r]==k)[0];times=np.load(P/'profile-analysis'/f'{policy}-r{r}-mapped.npz')['times']
   if not len(tids):continue
   durations.append((a[:,tids,1]-a[:,tids,0]).ravel());poll.append((a[:,tids,3]-a[:,tids,2]).ravel());starts.append((a[:,tids,0]-times[:,None]).ravel())
  if not durations:continue
  dur=np.concatenate(durations);po=np.concatenate(poll);st=np.concatenate(starts)
  row['stages'][name]={'task_instances':len(dur),'execution_ms_per_worker_mean_rank':float(dur.sum())/4/96/1e6,'poll_ms_per_worker_mean_rank':float(po.sum())/4/96/1e6,'duration_median_us':float(np.median(dur))/1000,'duration_p95_us':float(np.percentile(dur,95))/1000,'start_from_rank_pass_start_median_ms':float(np.median(st))/1e6}
 out[policy]=row
(P/'stage-comparison.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({p:{'chain_ms':v['relaxed_measured_duration_chain_ms'],'stages':{k:round(s['execution_ms_per_worker_mean_rank'],3) for k,s in v['stages'].items()}} for p,v in out.items()},indent=2))

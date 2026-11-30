"""Conservative cross-worker stealing opportunities in saved FIFO traces.
No GPU timestamp subtraction, no predicted speedup, no new policy execution.
"""
from pathlib import Path
import json,collections,statistics,time,sys
import numpy as np
from interval_queries import Availability,union_intervals,intersection_total
P=Path(__file__).resolve().parent;S=P.parent/'trace-attribution-20261109'
MODEL=P.parent/'producer-chain-20261116/analyze-producer-chains.py'
namespace={'__file__':str(MODEL)}
exec(compile(MODEL.read_text().split('alltrials=[]')[0],str(MODEL),'exec'),namespace)
G=namespace['G'];N=namespace['N'];stage=namespace['stage'];STAGES=namespace['STAGES'];TYPES=namespace['typ']
INVALID=9223372036854775806;TAG=0x1e00000000000000
MATH={101,108,110,116,118,119,120};SOURCE_AUDITED=MATH|{301};OVERHEADS=[0,0.5,1,2,5]
SID=((np.arange(N)-2)%96)//2

def dist(values):
 a=np.asarray(values)
 return {'count':len(a),'median_us':float(np.median(a))/1000,'p95_us':float(np.percentile(a,95))/1000,'max_us':float(a.max())/1000} if len(a) else {'count':0}

def fragments(starts,ends,ids,owner,busy):
 result=[]
 for a,b,k,w in zip(starts,ends,ids,owner):
  bs,be,bt=busy[int(w)];j=int(np.searchsorted(be,a,side='right'))
  while j<len(bs) and bs[j]<b:
   lo=max(int(a),int(bs[j]));hi=min(int(b),int(be[j]))
   if lo<hi:result.append((lo,hi,int(k),int(bt[j])))
   j+=1
 return np.array(result,dtype=np.int64).reshape(-1,4)

groups=[]
for r,g in enumerate(G):
 pr=collections.defaultdict(list);cc=collections.defaultdict(list)
 for t,x in enumerate(g['all_tasks'][2:],2):pr[x['trigger_event']].append(t)
 for t,x in enumerate(g['all_tasks'][2:],2):
  e=x['dependent_event']
  if e!=INVALID and not(e&TAG):cc[e].append(t)
 groups.append([(np.array(pr[e],np.int32),np.array(v,np.int32)) for e,v in cc.items()])
allrows=[];examples=[];tick=time.monotonic()
for trial in range(1,6):
 rankarrays=[np.load(S/f'4g-long-r{r}-t{trial}-mapped.npz')['tasks'] for r in range(4)]
 D=np.stack([a[:,:,1]-a[:,:,0] for a in rankarrays],axis=1)
 length,slack,_,_=namespace['chain_model'](D,keep=True)
 for rank,A in enumerate(rankarrays):
  I=len(A);assert I==17
  times=np.load(S/f'4g-long-r{rank}-t{trial}-mapped.npz')['times']
  ctx=np.load(P/f'queue-context-r{rank}-t{trial}.npz');q=ctx['queue'];sr=ctx['scheduler']
  ds=np.zeros((I,48),np.int64);de=ds.copy()
  for sid in range(48):
   rows=sr[sr[:,2]==sid];rows=rows[np.argsort(rows[:,0])]
   k=np.searchsorted(rows[:,0],times,side='left');assert np.all(k<len(rows))
   ds[:,sid]=rows[k,0];de[:,sid]=rows[k,1]
   owned=np.where(SID[2:]==sid)[0]+2
   assert np.all(A[:,owned,2]>=ds[:,sid,None])
   assert np.all(ds[:-1,sid]<times[1:])
  assert np.all(A[:,2:,8]//2==SID[None,2:])
  # Actual claim is inside queue/load range. Before its START is definitely
  # not yet prefetched; after its END is definitely privately prefetched.
  claimlo=np.zeros((I,N),np.int64);claimhi=claimlo.copy();busy={}
  for w in range(96):
   qr=q[q[:,2]==w];qr=qr[np.argsort(qr[:,0])];assert np.all(qr[1:,0]>=qr[:-1,1])
   ii,tt=np.where(A[:,:,8]==w);valid=tt>=2;ii,tt=ii[valid],tt[valid]
   ps=A[ii,tt,2];k=np.searchsorted(qr[:,1],ps,side='right')-1;assert np.all(k>=0)
   assert np.all(ps>=qr[k,1]);nxt=k+1;valid=nxt<len(qr)
   assert np.all(ps[valid]<qr[nxt[valid],0])
   assert int(np.bincount(k,minlength=len(qr)).max())<=16
   claimlo[ii,tt]=qr[k,0];claimhi[ii,tt]=qr[k,1]
   order=np.argsort(A[ii,tt,0]);ii,tt=ii[order],tt[order]
   bs,be=A[ii,tt,0],A[ii,tt,1];assert np.all(bs[1:]>=be[:-1])
   busy[w]=(bs,be,ii*N+tt)
  ready=np.zeros((I,N),np.int64);lower=ready.copy();ready[:,2]=times;lower[:,2]=times
  for pp,cc in groups[rank]:
   ready[:,cc]=A[:,pp,5].max(axis=1)[:,None];lower[:,cc]=A[:,pp,4].max(axis=1)[:,None]
  # Only locally and definitely unfinished polling is counted as a possible
  # helper interval. Queue/load and remote waits are not called idle.
  bi,bt=np.where((lower>0)&(A[:,:,2]<np.minimum(A[:,:,3],lower)))
  ba=A[bi,bt,2];bb=np.minimum(A[bi,bt,3],lower[bi,bt]);bw=A[bi,bt,8]
  base=json.loads((S/f'4g-long-r{rank}-t{trial}.json').read_text())
  assert abs(int((bb-ba).sum())/96/1e6-base['poll_local_unfinished_ms'])<1e-6
  avail=Availability(ba,bb);avunion=union_intervals(ba,bb)
  # Dispatch completion is a conservative publication upper bound for every
  # task in that scheduler partition; actual task enqueue timestamps are absent.
  pub=de[:,SID];pub[:,:2]=0
  logical=(ready>0)&(A[:,:,2]>ready);logical[:,:2]=False
  compatible=np.isin(TYPES[rank],list(SOURCE_AUDITED))[None,:]
  start=np.maximum(ready,pub)
  pertrace={'rank':rank,'trial':trial,'model_chain_ms':length/1e6,
   'locally_ready_before_own_poll_tasks':int(logical.sum()),
   'available_helper_blocked_worker_ms':float((bb-ba).sum())/96/1e6,
   'queue_timer_is_not_idle':True,'kinds':{}}
  for kind,a,b in [('unclaimed_global_queue',start,claimlo),('private_prefetched_buffer',np.maximum(start,claimhi),A[:,:,2])]:
   mask=logical&compatible&(b>a)
   it,task=np.where(mask);ids=it*N+task;owner=A[it,task,8]
   fr=fragments(a[it,task],b[it,task],ids,owner,busy)
   result={'candidate_tasks_before_busy_filter':len(ids),'donor_busy_fragments':len(fr),'by_overhead':{}}
   if not len(fr):
    result.update(candidate_tasks_with_foreign_blocked_worker=0,coexist_union_wall_ms=0,maximum_overlap_distribution={'count':0})
    for h in OVERHEADS:result['by_overhead'][str(h)]={'distinct_tasks_fitting':0,'math_tasks_fitting':0,'send_tasks_fitting':0,'model_zero_slack_tasks_fitting':0,'model_near_2us_tasks_fitting':0}
    pertrace['kinds'][kind]=result;continue
   fa,fb,code,donorbusy=fr.T;fi,ft=code//N,code%N
   service=A[fi,ft,5]-A[fi,ft,0] # includes measured completion signaling
   assert np.all(service>0)
   overlap=avail.maximum_overlap(fa,fb);positive=overlap>0
   result['candidate_tasks_with_foreign_blocked_worker']=len(np.unique(code[positive]))
   cu=union_intervals(fa,fb);result['coexist_union_wall_ms']=intersection_total(cu,avunion)/1e6
   unique=np.unique(code[positive]);maxper=np.array([overlap[code==k].max() for k in unique],dtype=np.int64)
   result['maximum_overlap_distribution']=dist(maxper)
   result['task_service_distribution']=dist(np.array([service[np.flatnonzero(code==k)[0]] for k in unique],dtype=np.int64))
   for h in OVERHEADS:
    overhead=int(round(h*1000));found,wi=avail.fit(fa,fb-overhead-1,service+overhead)
    unique=np.unique(code[found]);uit,ut=unique//N,unique%N
    modelslack=slack[uit,rank,ut]
    result['by_overhead'][str(h)]={'distinct_tasks_fitting':len(unique),
     'math_tasks_fitting':int(np.isin(TYPES[rank,ut],list(MATH)).sum()),
     'send_tasks_fitting':int((TYPES[rank,ut]==301).sum()),
     'model_zero_slack_tasks_fitting':int((modelslack==0).sum()),
     'model_near_2us_tasks_fitting':int((modelslack<=2000).sum()),
     'by_stage':dict(collections.Counter(STAGES[int(stage[rank,t])] for t in ut))}
    if h not in [0,1,2,5]:continue
    candidates=[]
    for fidx in np.flatnonzero(found):
     idx=int(wi[fidx]);raw=int(avail.order[idx]);helper=int(bw[raw]);victim=int(A[fi[fidx],ft[fidx],8]);assert helper!=victim
     begin=max(int(fa[fidx]),int(avail.start[idx]));compute_begin=begin+overhead;finish=compute_begin+int(service[fidx])
     assert compute_begin<int(fb[fidx]) and finish<=int(avail.end[idx])
     before=int(A[fi[fidx],ft[fidx],0])-compute_begin;assert before>0
     candidates.append((before,int(fidx),raw,helper,begin,finish))
    candidates.sort(reverse=True)
    # Largest lead and model-near-chain examples, capped and explicit witnesses.
    picks=candidates[:2]
    near=[x for x in candidates if slack[fi[x[1]],rank,ft[x[1]]]<=2000]
    picks+=near[:2]
    seen=set()
    for before,k,raw,helper,begin,finish in picks:
     if int(code[k]) in seen:continue
     seen.add(int(code[k]));t=int(ft[k]);i=int(fi[k]);don=int(donorbusy[k]);di,dt=divmod(don,N)
     examples.append({'rank':rank,'trial':trial,'kind':kind,'modeled_overhead_us':h,
      'iteration':i+1,'candidate_task':t,'candidate_type':int(TYPES[rank,t]),'candidate_stage':STAGES[int(stage[rank,t])],
      'victim_worker':int(A[i,t,8]),'victim_busy_task':dt,'victim_busy_iteration':di+1,'victim_busy_type':int(TYPES[rank,dt]),
      'helper_worker':helper,'helper_blocked_task':int(bt[raw]),'helper_blocked_iteration':int(bi[raw])+1,
      'claim_window_start_ns':int(fa[k]),'claim_window_end_ns':int(fb[k]),
      'ready_upper_ns':int(ready[i,t]),'all_partition_tasks_published_by_ns':int(pub[i,t]),
      'owner_prefetch_start_ns':int(claimlo[i,t]),'owner_prefetch_end_ns':int(claimhi[i,t]),
      'owner_poll_start_ns':int(A[i,t,2]),'original_execution_start_ns':int(A[i,t,0]),
      'helper_available_start_ns':int(ba[raw]),'helper_available_end_ns':int(bb[raw]),
      'hypothetical_start_ns':begin,'hypothetical_finish_ns':finish,'measured_service_us':int(service[k])/1000,
      'witness_execution_start_lead_us':before/1000,'relaxed_model_slack_us':int(slack[i,rank,t])/1000})
   pertrace['kinds'][kind]=result
  allrows.append(pertrace);(P/f'rank-{rank}-trial-{trial}.json').write_text(json.dumps(pertrace,indent=2)+'\n')
  print('TRACE_DONE',trial,rank,{k:(v['candidate_tasks_with_foreign_blocked_worker'],v['by_overhead']['2']['distinct_tasks_fitting']) for k,v in pertrace['kinds'].items()},'seconds',round(time.monotonic()-tick,1),flush=True)
means={}
for kind in ['unclaimed_global_queue','private_prefetched_buffer']:
 rows=[r['kinds'][kind] for r in allrows]
 means[kind]={'mean_candidate_tasks_with_foreign_blocked_worker_per_rank':statistics.mean(x['candidate_tasks_with_foreign_blocked_worker'] for x in rows),
 'mean_union_wall_ms_per_rank':statistics.mean(x['coexist_union_wall_ms'] for x in rows),
 'by_overhead':{str(h):{k:statistics.mean(x['by_overhead'][str(h)].get(k,0) for x in rows) for k in ['distinct_tasks_fitting','math_tasks_fitting','send_tasks_fitting','model_zero_slack_tasks_fitting','model_near_2us_tasks_fitting']} for h in OVERHEADS},
 'per_trace_max_overlap_us_range':[min(x['maximum_overlap_distribution'].get('max_us',0) for x in rows),max(x['maximum_overlap_distribution'].get('max_us',0) for x in rows)]}
out={'scope':{'source':'20 baseline FIFO four-GPU long-prompt rank traces','model':'Qwen3-8B','input_tokens':115,'batch':1,'generated_tokens':3,'trials':5,'ranks':4,'workers_per_rank':96},
'means':means,'per_trace':allrows,'examples':examples,
'compatibility':{'math_candidate_task_types':sorted(MATH),'additional_source_audited_send_type':301,'excluded_types':[107,111],
'basis':'Same-GPU workers use the same CTA/shared-memory configuration; selected kernels encode operands in descriptors rather than worker block index. This is source-level screening, not tested migration correctness.'},
'method':'Ready upper bounds from local producer signaling ends; conservative enqueue bound from scheduler partition dispatch end; ownership bounds from matching worker queue/load ranges. Donor must be executing another task. Helper must be in definitely unfinished LOCAL dependency polling. Execution plus modeled overhead must fit helper capacity; only claim/execution start, not full completion, must precede owner claim/poll deadline.',
'limitations':['No pure queue-empty-idle marker: queue/load intervals are not counted as confirmed helper availability.',
'Remote-readiness tasks excluded; aggregate publication bound excludes early dispatch opportunities.',
'Private-prefetched tasks require a new ownership protocol; they cannot be stolen safely from current queues.',
'Helper polling would need a cooperative block-level rewrite; current blocking NVSHMEM waits are not assumed interruptible.',
'Measured service times are held fixed; interference, migration costs and resulting dependency changes are not simulated.',
'Overhead scenarios are assumptions, not measured steal costs. Feasible tasks compete for the same helpers and windows.',
'Elapsed opportunity unions and start leads are not speedup bounds or end-to-end predictions.',
'Model slack uses the prior relaxed global dependency model, not a proven observed critical path.']}
(P/'stealing-analysis.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(means,indent=2),flush=True)

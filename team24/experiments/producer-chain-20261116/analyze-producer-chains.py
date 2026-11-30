"""Baseline four-GPU long-prompt producer attribution and dependency-chain model.
No subtraction of timestamps between GPUs. Send durations are zero in the
conservative fixed-duration dependency model, since remote signal delivery is
not timestamped at the receiving GPU.
"""
from pathlib import Path
import json,collections,re,time,statistics,csv
import numpy as np
P=Path(__file__).resolve().parent;S=P.parent/'trace-attribution-20261109'
INVALID=9223372036854775806;TAG=0x1e00000000000000
LABELS={'attention':'Attention kernel','mlp_gate_up':'MLP gate/up projection','lm_head':'LM head',
'qkv':'QKV projection','attention_output':'Attention output projection','mlp_down':'MLP down projection',
'attention_reduce':'Attention local reduction (includes quiet)','mlp_reduce':'MLP local reduction (includes quiet)',
'pre_attention_norm':'Pre-attention RMSNorm','post_attention_norm':'Post-attention RMSNorm','final_norm':'Final RMSNorm',
'embedding':'Embedding','mlp_activation':'MLP activation','sampling':'Sampling','attention_send':'Attention send','mlp_send':'MLP send'}
G=[json.loads((S/'graphs'/f'four-long-task_graph_{r}.json').read_text()) for r in range(4)]
N=len(G[0]['all_tasks']);producers=collections.defaultdict(list);consumers=collections.defaultdict(list);event_ids={}
for r,g in enumerate(G):
 for t,x in enumerate(g['all_tasks'][2:],2):
  e=x['trigger_event'];producers[e].append((r,t));event_ids.setdefault(e,len(event_ids))
for r,g in enumerate(G):
 for t,x in enumerate(g['all_tasks'][2:],2):
  d=x['dependent_event']
  if d!=INVALID:
   assert len(producers[d])==g['all_events'][d&0xffffffff]['num_triggers']
   assert all(j<t for rr,j in producers[d]);consumers[d].append((r,t))
STAGES=list(LABELS);si={s:i for i,s in enumerate(STAGES)}
dep=np.full((4,N),-1,np.int32);sig=dep.copy();typ=dep.copy();stage=dep.copy();layer=dep.copy();ends=[];localgroups=[[] for _ in range(4)]

def task_stage(task):
 ty=task['task_type'];names=' '.join(x['base_ptr'] for x in task['inputs'])
 if ty==101:return 'embedding'
 if ty==116:return 'attention'
 if ty==118:return 'mlp_activation'
 if ty in [110,111]:return 'sampling'
 if ty==119:
  if 'model_norm_weight' in names:return 'final_norm'
  return 'post_attention_norm' if 'post_attn_layernorm' in names else 'pre_attention_norm'
 if ty==120:
  if 'lm_head' in names:return 'lm_head'
  return 'mlp_gate_up' if 'gatedup_proj' in names else 'qkv'
 if ty==108:return 'mlp_down' if 'down_proj' in names else 'attention_output'
 if ty==107:return 'attention_reduce' if task['inputs'][0]['base_ptr']=='attn_proj_out' else 'mlp_reduce'
 if ty==301:return 'attention_send' if task['inputs'][0]['base_ptr']=='attn_proj_out' else 'mlp_send'
 raise ValueError((ty,names))

for r,g in enumerate(G):
 lastlayer=-1
 for t,x in enumerate(g['all_tasks'][2:],2):
  names=' '.join(i['base_ptr'] for i in x['inputs']);hit=re.search(r'layer_(\d+)_',names)
  if hit:lastlayer=int(hit[1])
  st=task_stage(x);stage[r,t]=si[st];layer[r,t]=lastlayer if st not in ['embedding','final_norm','lm_head','sampling'] else -1
  typ[r,t]=x['task_type'];sig[r,t]=event_ids[x['trigger_event']]
  if x['dependent_event']!=INVALID:dep[r,t]=event_ids[x['dependent_event']]
 ends.append([event_ids[e] for e in producers if ((e>>32)&0xffff)==r and g['all_events'][e&0xffffffff]['event_type']==910])
 for e,cc in consumers.items():
  if (e&TAG) or ((e>>32)&0xffff)!=r:continue
  pp=producers[e];assert all(rr==r for rr,t in pp)
  localgroups[r].append((e,np.array([t for rr,t in pp],dtype=np.int32),np.array([t for rr,t in cc],dtype=np.int32)))
assert all(len(x)==1 for x in ends)

# O(tasks + events), retaining cross-GPU dependencies and rank-local iteration
# end -> next root edges. No global barrier is invented between graph passes.
def chain_model(D,scale_stage=None,keep=False):
 I=len(D);dp=np.zeros((I,4,N),np.int64) if keep else None
 prev=np.full((I,4,N),-1,np.int64) if keep else None
 oldends=[(-1,0)]*4;maxval=0;maxnode=-1
 for it in range(I):
  best=np.zeros(len(event_ids),np.int64);bp=np.full(len(event_ids),-1,np.int64)
  for t in range(2,N):
   for r in range(4):
    e=dep[r,t];parent,base=(int(bp[e]),int(best[e])) if e>=0 else oldends[r]
    dur=0 if typ[r,t]==301 else int(D[it,r,t])
    if scale_stage is not None and stage[r,t]==scale_stage:dur=dur*9//10
    value=base+dur;node=(it*4+r)*N+t
    if keep:dp[it,r,t]=value;prev[it,r,t]=parent
    se=sig[r,t]
    if value>best[se]:best[se]=value;bp[se]=node
    if value>maxval:maxval=value;maxnode=node
  oldends=[max(((int(bp[e]),int(best[e])) for e in ends[r]),key=lambda x:x[1]) for r in range(4)]
 if not keep:return maxval
 # Reverse dependency distances for slack in the SAME relaxed model.
 tail=np.zeros_like(dp);nextroot=[0]*4
 for it in range(I-1,-1,-1):
  best=np.zeros(len(event_ids),np.int64)
  for t in range(N-1,1,-1):
   for r in range(4):
    future=int(best[sig[r,t]])
    if sig[r,t]==ends[r][0]:future=max(future,nextroot[r])
    dur=0 if typ[r,t]==301 else int(D[it,r,t]);tail[it,r,t]=dur+future
    e=dep[r,t]
    if e>=0:best[e]=max(int(best[e]),int(tail[it,r,t]))
  nextroot=[int(tail[it,r,2]) for r in range(4)]
 weights=D.copy();weights[:,typ==301]=0
 slack=maxval-(dp+tail-weights)
 assert int(slack[:,:,2:].min())>=0
 path=[];cur=maxnode;totals=collections.Counter()
 while cur>=0:
  it,r,t=np.unravel_index(cur,dp.shape);d=0 if typ[r,t]==301 else int(D[it,r,t]);st=STAGES[stage[r,t]]
  path.append({'iteration':int(it)+1,'rank':int(r),'task':int(t),'type':int(typ[r,t]),'stage':st,'layer':int(layer[r,t]),'duration_us':d/1e3})
  totals[st]+=d;cur=int(prev[it,r,t])
 return maxval,slack,list(reversed(path)),totals

alltrials=[];stage_rows=[];examples=[];tick=time.monotonic()
for trial in range(1,6):
 A=[np.load(S/f'4g-long-r{r}-t{trial}-mapped.npz')['tasks'] for r in range(4)]
 I=len(A[0]);assert I==17 and all(a.shape==(17,N,10) for a in A)
 D=np.stack([a[:,:,1]-a[:,:,0] for a in A],axis=1)
 length,slack,path,chainparts=chain_model(D,keep=True)
 (P/f'trial-{trial}-relaxed-chain.json').write_text(json.dumps({'length_ms':length/1e6,'path':path},indent=2)+'\n')
 c=collections.defaultdict(collections.Counter);same_clock_examples=[]
 for r,ar in enumerate(A):
  for event,pp,cc in localgroups[r]:
   chosen=pp[ar[:,pp,4].argmax(axis=1)]
   lo=ar[:,pp,4].max(axis=1)
   st=ar[:,cc,2];en=np.minimum(ar[:,cc,3],lo[:,None])
   for it,j0 in enumerate(chosen):
    j=int(j0);row=ar[it,j];start=st[it];end=en[it]
    def overlap(a,b):return np.maximum(0,np.minimum(end,b)-np.maximum(start,a))
    notstarted=overlap(0,int(row[0]));running=overlap(int(row[0]),int(row[1]));after=overlap(int(row[1]),int(row[4]))
    stg=STAGES[stage[r,j]];v=c[stg]
    v['producer_not_started_ns']+=int(notstarted.sum());v['producer_executing_ns']+=int(running.sum());v['producer_pre_signal_gap_ns']+=int(after.sum())
    # A task can be unstarted because its own inputs are unfinished. Readiness
    # bounds for local producers use release envelopes on this SAME GPU.
    own=G[r]['all_tasks'][j]['dependent_event'];readylo=readyhi=None
    if own==INVALID:readylo=readyhi=int(np.load(S/f'4g-long-r{r}-t{trial}-mapped.npz')['times'][it])
    elif not own&TAG:
     upstream=[t for rr,t in producers[own] if rr==r]
     readylo=int(ar[it,upstream,4].max());readyhi=int(ar[it,upstream,5].max())
    if readyhi is not None:
     v['not_started_own_inputs_definitely_unfinished_ns']+=int(overlap(0,min(readylo,int(row[0]))).sum())
     v['not_started_release_uncertain_ns']+=int(overlap(readylo,min(readyhi,int(row[0]))).sum())
     v['ready_but_not_executing_ns']+=int(overlap(readyhi,int(row[0])).sum())
     v['ready_before_own_poll_ns']+=int(overlap(readyhi,min(int(row[2]),int(row[0]))).sum())
    else:
     v['not_started_remote_readiness_unresolved_ns']+=int(notstarted.sum())
     v['during_own_remote_poll_ns']+=int(overlap(int(row[2]),min(int(row[3]),int(row[0]))).sum())
    v['model_zero_slack_execution_wait_ns']+=int(running.sum()) if slack[it,r,j]==0 else 0
    v['model_within_2us_slack_execution_wait_ns']+=int(running.sum()) if slack[it,r,j]<=2000 else 0
    # Concrete examples: consumer and chosen producer share a GPU clock.
    score=int(running.sum())
    if score>0:
     idx=int(running.argmax());consumer=int(cc[idx]);cr=ar[it,consumer];pdep=G[r]['all_tasks'][j]['dependent_event']
     candidate={'trial':trial,'rank':r,'iteration':it+1,'producer_task':j,'producer_stage':stg,
      'producer_type':int(typ[r,j]),'producer_layer':int(layer[r,j]),'producer_worker':int(row[8]),
      'consumer_task':consumer,'consumer_stage':STAGES[stage[r,consumer]],'consumer_worker':int(cr[8]),
      'consumer_count_in_group':len(cc),'consumer_wait_during_this_producer_execution_us':int(running[idx])/1e3,
      'aggregate_consumer_wait_during_execution_us':score/1e3,'producer_duration_us':int(row[1]-row[0])/1e3,
      'relaxed_model_slack_us':int(slack[it,r,j])/1e3,'producer_own_readiness_upper_ns':readyhi,
      'producer_own_readiness_lower_ns':readylo,'producer_own_dependency_event':int(pdep),
      'producer_start_ns':int(row[0]),'producer_end_ns':int(row[1]),'producer_signal_start_ns':int(row[4]),
      'consumer_poll_start_ns':int(cr[2]),'consumer_poll_end_ns':int(cr[3]),
      'consumer_start_ns':int(cr[0]),'score_ns':score}
     same_clock_examples.append(candidate)
 # Reconcile direct local wait with the previously independently computed totals.
 total=sum(sum(v[k] for k in ['producer_not_started_ns','producer_executing_ns','producer_pre_signal_gap_ns']) for v in c.values())
 previous=sum(json.loads((S/f'4g-long-r{r}-t{trial}.json').read_text())['poll_local_unfinished_ms'] for r in range(4))
 assert abs(total/96/1e6-previous)<1e-6
 parts=sum(v['not_started_own_inputs_definitely_unfinished_ns']+v['not_started_release_uncertain_ns']+v['ready_but_not_executing_ns']+v['not_started_remote_readiness_unresolved_ns'] for v in c.values())
 assert parts==sum(v['producer_not_started_ns'] for v in c.values())
 for stg,v in c.items():
  row={'trial':trial,'stage':stg,'label':LABELS[stg]}
  row.update({k.removesuffix('_ns')+'_ms_per_worker':value/4/96/1e6 for k,value in v.items()})
  row['selected_relaxed_chain_ms']=chainparts[stg]/1e6;stage_rows.append(row)
 same_clock_examples.sort(key=lambda x:x['score_ns'],reverse=True)
 # Keep independent high-wait and low-model-slack examples, not only one event.
 for wanted in ['attention','mlp_gate_up','lm_head','qkv','attention_output','mlp_down']:
  selected=[x for x in same_clock_examples if x['producer_stage']==wanted]
  examples.extend(selected[:2])
  critical=[x for x in selected if x['relaxed_model_slack_us']<=2]
  for x in critical[:2]:
   if x not in examples:examples.append(x)
 sens={}
 for stg in ['attention','mlp_gate_up','lm_head','qkv','attention_output','mlp_down']:
  changed=chain_model(D,scale_stage=si[stg]);sens[stg]={'model_length_after_10pct_duration_reduction_ms':changed/1e6,'model_chain_reduction_ms':(length-changed)/1e6}
 spans=[json.loads((S/f'4g-long-r{r}-t{trial}.json').read_text())['span_ms'] for r in range(4)]
 # A global elapsed span is at least the largest individual GPU span, but the
 # largest rank's actor duration is not a synchronized global start/end span.
 alltrials.append({'trial':trial,'relaxed_dependency_chain_ms':length/1e6,'max_rank_actor_span_ms':max(spans),
 'mean_rank_actor_span_ms':statistics.mean(spans),'selected_chain_by_stage_ms':{k:v/1e6 for k,v in chainparts.items()},'sensitivity':sens})
 print('TRIAL_DONE',trial,'relaxed_chain_ms',length/1e6,'max_rank_span_ms',max(spans),'seconds',round(time.monotonic()-tick,1),flush=True)

fields=sorted({k for row in stage_rows for k in row if k.endswith('ms_per_worker')})
means=[]
for stg in STAGES:
 rows=[x for x in stage_rows if x['stage']==stg]
 if not rows:continue
 means.append({'stage':stg,'label':LABELS[stg],**{k:sum(x.get(k,0) for x in rows)/5 for k in fields},
 'selected_relaxed_chain_ms':sum(x['selected_relaxed_chain_ms'] for x in rows)/5})
means.sort(key=lambda x:x['producer_executing_ms_per_worker'],reverse=True)
out={'scope':{'source':'Nov8-9 baseline FIFO four-GPU traces','model':'Qwen/Qwen3-8B','input_tokens':115,'batch':1,'output_tokens':3,'trials':5,'ranks_per_trial':4,'graph_passes':17},
 'graph_validation':{'tasks_per_rank_per_graph':N-2,'dependency_edges_per_graph':sum(len(producers[e])*len(cc) for e,cc in consumers.items()),'all_producer_counts_match':True,'all_predecessor_task_ids_earlier':True},
 'local_wait_by_producer_stage':means,'trials':alltrials,'examples':examples,
 'model_method':'Global event DAG with measured non-send task durations, zero-duration send nodes, all explicit remote edges, and per-rank end-event to next-iteration root edges. No cross-GPU timestamp subtraction and no invented global iteration barrier.',
 'limitations':['Task IDs reconstructed from validated deterministic baseline FIFO replay.','Direct wait attribution selects a concrete last-signaling-start local producer witness; concurrent consumer waits are summed and divided by workers and ranks, not end-to-end time.',
 'Queued-only time cannot be established without enqueue timestamps; ready-but-not-executing includes worker assignment, dependency checks, barriers and runtime gaps.',
 'Send nodes have zero duration to avoid assuming that remote arrival follows sender task end. This relaxes communication delays and is a fixed-measured-duration model, not a complete observed critical path.',
 'Local reduction task duration includes nvshmem_quiet and arithmetic.',
 'Zero slack and duration-reduction sensitivities refer to the relaxed model only. They do not prove a task gates observed application completion or predict a realizable speedup.',
 'GPU clocks are not directly aligned; remote last-arrival attribution remains unresolved.']}
(P/'producer-chain-analysis.json').write_text(json.dumps(out,indent=2)+'\n')
with (P/'producer-stage-summary.csv').open('w',newline='') as f:
 keys=['stage','label',*fields,'selected_relaxed_chain_ms'];w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(means)
print(json.dumps(means,indent=2),flush=True)

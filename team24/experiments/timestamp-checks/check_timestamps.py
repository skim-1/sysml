"""Audit all attention stages plus contrasting timestamps in existing traces.
Uses reconstructed IDs already validated in the five-trial follow-up.
"""
import csv,json,bisect,statistics,re,gc
from pathlib import Path
from collections import defaultdict,Counter
root=Path(__file__).resolve().parent;data=root.parent/'assigned-sm-followup'
samples=[];trial_summaries=[];contrasts=[]
for case in ['short','long']:
 d=data/case;g=json.loads((d/'task_graph_0.json').read_text());tasks=g['all_tasks'];prod=defaultdict(list)
 for tid,q in enumerate(tasks):prod[q['trigger_event']].append(tid)
 gates={e:ids for e,ids in prod.items()if len(ids)==8 and all(tasks[i]['task_type']==116 for i in ids)}
 assert len(gates)==36
 layers={e:int(re.search(r'layer_(\d+)_',tasks[ids[0]]['inputs'][1]['base_ptr']).group(1))for e,ids in gates.items()}
 def waiting_kind(tid):
  q=tasks[tid];ps=prod.get(q['dependent_event'],[])
  if ps and all(tasks[i]['task_type']==116 for i in ps):return 'wait_attention'
  if ps and all(tasks[i]['task_type']==108 and tasks[i]['inputs'][0]['base_ptr']=='attn_out'for i in ps):return 'wait_projection'
  if ps and all(tasks[i]['task_type']==119 and tasks[i]['inputs'][0]['base_ptr']=='attn_proj_out'for i in ps):return 'wait_normalization'
  return 'wait_other'
 for trial in range(5):
  a=d/f'assigned.trial-{trial:02d}-analysis';f=d/f'assigned.trial-{trial:02d}.csv'
  first=next(csv.DictReader(f.open()));assert int(first['event_no'])in(0,4);origin=int(first['start_ns'])
  m=list(csv.DictReader((a/'mapped-compute-tasks.csv').open()))
  for x in m:
   for k in x:x[k]=int(x[k])
  bykey={(x['iteration'],x['task_id']):x for x in m};N=max(x['iteration']for x in m)
  cw=defaultdict(list);ww=defaultdict(list)
  for x in m:cw[x['block_id']].append(x);ww[x['block_id']].append(x)
  for v in cw.values():v.sort(key=lambda x:x['start_ns'])
  for v in ww.values():v.sort(key=lambda x:x['wait_start'])
  cs={w:[x['start_ns']for x in v]for w,v in cw.items()};ws={w:[x['wait_start']for x in v]for w,v in ww.items()}
  r=list(csv.DictReader((a/'task-readiness.csv').open()));rs={};re_={}
  for bound in ['lower','upper']:
   intervals=[(int(x[f'ready_{bound}_ns']),int(x['compute_start_ns']))for x in r if int(x[f'ready_{bound}_ns'])<int(x['compute_start_ns'])]
   rs[bound]=sorted(x for x,y in intervals);re_[bound]=sorted(y for x,y in intervals)
  del r,intervals
  def snapshot(t):
   counts=Counter();active=[];heads=[]
   for w in range(96):
    j=bisect.bisect_right(cs[w],t)-1
    if j>=0 and cw[w][j]['end_ns']>t:
     x=cw[w][j];counts['compute']+=1;active.append(x);continue
    j=bisect.bisect_right(ws[w],t)-1
    if j>=0 and ww[w][j]['wait_end']>t:
     x=ww[w][j];counts[waiting_kind(x['task_id'])]+=1;heads.append(x);continue
    counts['other_phase_or_marker_gap']+=1
   out={k:counts[k]for k in ['compute','wait_attention','wait_projection','wait_normalization','wait_other','other_phase_or_marker_gap']}
   out['ready_definite']=bisect.bisect_right(rs['upper'],t)-bisect.bisect_right(re_['upper'],t)
   out['ready_possible']=bisect.bisect_right(rs['lower'],t)-bisect.bisect_right(re_['lower'],t)
   return out,active,heads
  common=0;pattern=0;no_ready=0;attention_spans=[]
  for it in range(1,N+1):
   for event,ids in gates.items():
    z=[bykey[it,i]for i in ids];lo=max(x['start_ns']for x in z);hi=min(x['end_ns']for x in z)
    assert lo<hi,('no common attention overlap',case,trial,it,event)
    t=(lo+hi)//2;counts,active,heads=snapshot(t)
    assert {x['task_id']for x in active}==set(ids)
    assert bykey[it,2]['end_ns']<=t
    for head in heads:
     parent_ids=prod[tasks[head['task_id']]['dependent_event']]
     assert parent_ids and max(bykey[it,j]['signal_start']for j in parent_ids)>t, ('head not definitely blocked',case,trial,it,head['task_id'])
    exact=counts['compute']==8 and counts['wait_attention']==64 and counts['wait_projection']==8 and counts['wait_normalization']==16 and counts['wait_other']==0 and counts['other_phase_or_marker_gap']==0
    common+=1;pattern+=exact;no_ready+=counts['ready_possible']==0
    samples.append({'case':case,'trial':trial+1,'iteration':it,'layer':layers[event],'time_ms':(t-origin)/1e6,'attention_gate':event,'exact_8_64_8_16_pattern':exact,**counts})
    attention_spans.append((min(x['start_ns']for x in z),max(x['end_ns']for x in z)))
  attention_spans.sort();assert all(a[1]<=b[0]for a,b in zip(attention_spans,attention_spans[1:]))
  trial_summaries.append({'case':case,'trial':trial+1,'iterations':N,'stages_sampled':common,'exact_pattern_samples':pattern,'zero_possible_ready_samples':no_ready,'attention_stage_union_wall_ms':sum(b-a for a,b in attention_spans)/1e6})
  # Contrasting snapshots in the final short trace: no assumption that all
  # worker waits in a whole invocation are caused by attention.
  if case=='short'and trial==4:
   x=bykey[2,2];t=(x['start_ns']+x['end_ns'])//2;counts,active,heads=snapshot(t)
   contrasts.append({'stage':'Embedding','time_ms':(t-origin)/1e6,'iteration':2,'compute_task_types':dict(Counter(tasks[x['task_id']]['task_type']for x in active)),'wait_task_types':dict(Counter(tasks[x['task_id']]['task_type']for x in heads)),**counts})
   ids=[i for i,q in enumerate(tasks)if q['dependent_event']==12];assert len(ids)==64
   z=[bykey[2,i]for i in ids];lo=max(x['start_ns']for x in z);hi=min(x['end_ns']for x in z);assert lo<hi;t=(lo+hi)//2;counts,active,heads=snapshot(t)
   contrasts.append({'stage':'Attention output projection','time_ms':(t-origin)/1e6,'iteration':2,'compute_task_types':dict(Counter(tasks[x['task_id']]['task_type']for x in active)),'wait_task_types':dict(Counter(tasks[x['task_id']]['task_type']for x in heads)),**counts})
   changes=Counter()
   for x in m:changes[x['start_ns']]+=1;changes[x['end_ns']]-=1
   n=0;last=None;runs=[]
   for t,delta in sorted(changes.items()):
    if last is not None and n==96 and t>last:
     if runs and runs[-1][1]==last:runs[-1][1]=t
     else:runs.append([last,t])
    n+=delta;last=t
   lo,hi=max(runs,key=lambda x:x[1]-x[0]);t=(lo+hi)//2;counts,active,heads=snapshot(t)
   contrasts.append({'stage':'All workers computing','time_ms':(t-origin)/1e6,'iteration':active[0]['iteration'],'compute_task_types':dict(Counter(tasks[x['task_id']]['task_type']for x in active)),**counts})
  del m,bykey,cw,ww,cs,ws,rs,re_;gc.collect()
summary={'method':'One timestamp at the midpoint of the common compute overlap of all eight attention producers, for every layer and graph iteration in all ten saved traces. Counts and readiness are from timestamps and validated reconstructed task IDs, not pixels.','selection_limit':'These are systematic attention-stage snapshots, not a random sample of all elapsed time. Passing every sample does not establish the pattern at every instant or that attention dominates total latency.','total_snapshots':len(samples),'exact_8_64_8_16_samples':sum(x['exact_8_64_8_16_pattern']for x in samples),'zero_possible_ready_samples':sum(x['ready_possible']==0 for x in samples),'trial_summaries':trial_summaries,'contrasting_snapshots':contrasts}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (root/'attention-snapshots.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(samples[0]));w.writeheader();w.writerows(samples)
chosen=[]
for case,it,layer in [('short',1,0),('short',2,0),('short',4,18),('short',7,35),('long',1,0),('long',9,18),('long',17,35)]:
 chosen.append(next(x for x in samples if x['case']==case and x['trial']==5 and x['iteration']==it and x['layer']==layer))
(root/'selected-snapshots.json').write_text(json.dumps(chosen,indent=2)+'\n')
with (root/'selected-snapshots.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(chosen[0]));w.writeheader();w.writerows(chosen)
print(json.dumps(summary,indent=2));print('Selected snapshots:',[(x['case'],x['iteration'],x['layer'],x['time_ms'])for x in chosen])

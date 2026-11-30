"""Vectorized full reduction checks; original analyzer generates bounded witnesses.
Original analyzer retained unchanged; output files use -fast suffix.
"""
from pathlib import Path
from collections import Counter
import types,sys,numpy as np
script=Path(__file__).with_name('analyze-stages.py')
src=script.read_text().replace('stage-analysis.json','stage-analysis-fast.json').replace('stage-first-differences.csv','stage-first-differences-fast.csv').replace('stage-reduction-inputs.csv','stage-reduction-inputs-fast.csv')
s=types.ModuleType('stage_original');exec(compile(src,str(script),'exec'),s.__dict__)
original=s.check_reductions

def fast_check(graphs,caps,gold,limits,outputs,incoming):
 counts=Counter();candidates=[];firstsuspect=None
 plans=[]
 for rank,g in enumerate(graphs):
  cap=caps[rank];ids=np.flatnonzero(cap['meta'][:,0]==3);bases=cap['meta'][ids,1]
  ps=np.array([s.producer_for(outputs[rank],g,g['all_tasks'][int(t)]['inputs'][0],int(t)) for t in ids],dtype=np.int64)
  assert np.all(ps>=0)
  links={}
  for sender in range(len(graphs)):
   if sender==rank:continue
   send=[]
   for tid in ids:
    matches=[x for r,x in incoming[g['all_tasks'][int(tid)]['dependent_event']] if r==sender]
    assert len(matches)==1
    send.append(matches[0])
   send=np.array(send,dtype=np.int64)
   prod=np.array([s.producer_for(outputs[sender],graphs[sender],graphs[sender]['all_tasks'][int(t)]['inputs'][0],int(t)) for t in send],dtype=np.int64)
   assert np.all(prod>=0)
   links[sender]=(send,prod)
  plans.append((ids,bases,ps,links))
 for epoch in range(1,max(limits,default=0)+1):
  for rank,g in enumerate(graphs):
   if epoch>limits[rank]:continue
   cap=caps[rank];ids,bases,ps,links=plans[rank];n=len(ids)
   local=cap['records'][epoch,bases+1];post=cap['records'][epoch,cap['meta'][ps,1]]
   checked=local.any(axis=1)&post.any(axis=1)
   lb=checked&np.any(local!=post,axis=1)
   counts['reductions_checked']+=n;counts['local_inputs_checked']+=int(checked.sum())
   counts['local_input_differs_from_post_compute']+=int(lb.sum())
   anybad=lb.copy();sourceok=np.ones(n,bool);incomingbad=np.zeros(n,bool);missing=np.zeros(n,bool)
   for sender,(send,prod) in links.items():
    if epoch>limits[sender]:missing[:]=True;sourceok[:]=False;continue
    sc=caps[sender]
    compatible=(np.minimum(cap['meta'][ids,2],int(cap['active'][epoch]))==np.minimum(sc['meta'][send,2],int(sc['active'][epoch])))&(cap['meta'][ids,3]==sc['meta'][send,3])
    recv=cap['records'][epoch,bases+2+sender];before=sc['records'][epoch,sc['meta'][send,1]];after=sc['records'][epoch,sc['meta'][prod,1]]
    srcvalid=before.any(axis=1)&after.any(axis=1)&compatible
    recvvalid=recv.any(axis=1)&before.any(axis=1)&compatible
    sb=srcvalid&np.any(before!=after,axis=1);rb=recvvalid&np.any(recv!=before,axis=1)
    sourceok &= srcvalid&np.all(before==after,axis=1)
    incomingbad |=rb;anybad|=sb|rb
    counts['remote_input_checks']+=n
    counts['send_source_differs_from_post_compute']+=int(sb.sum())
    counts['incoming_differs_from_before_send']+=int(rb.sum())
   counts['reductions_without_all_remote_links']+=int(missing.sum())
   suspect=sourceok&incomingbad&~missing
   counts['reductions_with_matching_sources_but_different_incoming']+=int(suspect.sum())
   for k in np.flatnonzero(anybad)[:10]:candidates.append((epoch,int(ids[k]),rank))
   suspect_ids=np.flatnonzero(suspect)
   if len(suspect_ids):
    item=(epoch,int(ids[suspect_ids[0]]),rank)
    if firstsuspect is None or item<firstsuspect:firstsuspect=item
 candidates=sorted(candidates)[:10]
 if firstsuspect is not None:candidates.append(firstsuspect)
 if candidates:
  keep=[set() for _ in graphs]
  for ep,tid,rank in candidates:keep[rank].add(tid)
  filtered=[]
  for rank,c in enumerate(caps):
   cc=dict(c);meta=c['meta'].copy();mask=meta[:,0]==3;meta[mask,0]=1
   for tid in keep[rank]:meta[tid,0]=3
   cc['meta']=meta;filtered.append(cc)
  witnesses=original(graphs,filtered,gold,limits,outputs,incoming)
 else:witnesses={'first_matching_sources_bad_incoming':None,'first_10_input_mismatch_witnesses':[]}
 # Original Counter omits zero keys; preserve identical output convention.
 return {'counts':{k:int(v) for k,v in counts.items() if v},
         'first_matching_sources_bad_incoming':witnesses['first_matching_sources_bad_incoming'],
         'first_10_input_mismatch_witnesses':witnesses['first_10_input_mismatch_witnesses']}
s.check_reductions=fast_check

def fast_outputs(graph,current,gold,limit):
 m,gm=current['meta'],gold['meta']
 ids=np.flatnonzero(np.isin(m[:,0],(1,3))&(m[:,1]>=0)&np.isin(gm[:,0],(1,3))&(gm[:,1]>=0))
 types=np.array([x['task_type'] for x in graph['all_tasks']],dtype=np.int32)
 shape=(m[ids,2]>0)&(m[ids,3]>0)&(gm[ids,2]>0)&(gm[ids,3]>0)
 bad=[];missing=compared=total=0
 for epoch in range(1,limit+1):
  active=int(current['active'][epoch]);ga=int(gold['active'][epoch])
  if active==0 or ga==0:continue
  valid=shape&((types[ids]!=119)|(m[ids,6]<active))&((types[ids]!=119)|(gm[ids,6]<ga))
  vi=ids[valid];a=current['records'][epoch,m[vi,1]];b=gold['records'][epoch,gm[vi,1]]
  recorded=a.any(axis=1)&b.any(axis=1);different=recorded&np.any(a!=b,axis=1)
  missing+=int((~recorded).sum());compared+=int(recorded.sum());total+=int(different.sum())
  for k in np.flatnonzero(different)[:max(0,10-len(bad))]:
   tid=int(vi[k]);item=s.task_info(graph,m,tid)
   item.update(epoch=epoch,active=active,observed_hash=[int(x) for x in a[k]],fifo_hash=[int(x) for x in b[k]])
   bad.append(item)
 return {'compared_output_hashes':compared,'different_output_hashes':total,'missing_expected_output_hashes':missing,'first_different_output':bad[0] if bad else None,'first_10_different_outputs':bad}
s.compare_outputs=fast_outputs
s.main()

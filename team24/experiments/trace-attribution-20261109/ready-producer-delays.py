"""Unique ready-but-unstarted producers whose local consumers are polling.
Readiness uses producer signaling-end bounds. No enqueue timestamp is inferred.
"""
from pathlib import Path
import json,collections,numpy as np,csv,statistics
P=Path(__file__).resolve().parent;graphs={};rows=[];examples=[]
def union(xs):
 out=[]
 for a,b in sorted(xs):
  if a>=b:continue
  if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
  else:out.append([a,b])
 return out
def dist(a):
 return {'count':len(a),'median_us':float(np.median(a))/1e3,'p95_us':float(np.percentile(a,95))/1e3,'max_us':max(a)/1e3}if a else{'count':0}
for f in sorted(P.glob('[14]g-*-r?-t?.json')):
 b=json.load(open(f));n,case,rank=b['gpus'],b['case'],b['rank'];key=n,case,rank
 if key not in graphs:
  g=json.load(open(P/'graphs'/f'{"one"if n==1 else "four"}-{case}-task_graph_{rank}.json'));ts=g['all_tasks'];pr=collections.defaultdict(list);cs=collections.defaultdict(list)
  for t,x in enumerate(ts[2:],2):pr[x['trigger_event']].append(t)
  for t,x in enumerate(ts[2:],2):
   if x['dependent_event']in pr:cs[x['dependent_event']].append(t)
  graphs[key]=(cs,pr,[t['dependent_event']for t in ts],[t['task_type']for t in ts])
 cs,pr,deps,types=graphs[key];z=np.load(f.with_name(f.stem+'-mapped.npz'));a=z['tasks'];times=z['times'];windows={};consumer_total=0
 for dep,cc in cs.items():
  pp=pr[dep];j=np.array(pp)[a[:,pp,4].argmax(axis=1)]
  for it,jj in enumerate(j):
   pp2=pr.get(deps[jj],[]);ready=int(a[it,pp2,5].max())if pp2 else(int(times[it])if deps[jj]==9223372036854775806 else None)
   if ready is None:continue
   start=int(a[it,jj,0]);ps=a[it,cc,2];en=np.minimum(a[it,cc,3],start);lo=np.maximum(ps,ready);mask=en>lo
   if not mask.any():continue
   k=it,int(jj);assert k not in windows
   intervals=[(int(x),int(y))for x,y in zip(lo[mask],en[mask])];u=union(intervals);consumer_total+=sum(y-x for x,y in intervals)
   windows[k]={'ready':ready,'start':start,'overlaps':u,'worker':int(a[it,jj,8]),'type':int(types[jj]),'poll_start':int(a[it,jj,2]),'poll_end':int(a[it,jj,3]),'barrier_start':int(a[it,jj,6]),'barrier_end':int(a[it,jj,7]),'waiting_consumer_count':int(mask.sum())}
 ds=[v['start']-v['ready']for v in windows.values()];before_poll=[max(0,v['poll_start']-v['ready'])for v in windows.values()];own_poll=[max(0,v['poll_end']-max(v['ready'],v['poll_start']))for v in windows.values()];own_barrier=[max(0,v['barrier_end']-max(v['ready'],v['barrier_start']))for v in windows.values()];over=[sum(y-x for x,y in v['overlaps'])for v in windows.values()];wall=union([x for v in windows.values()for x in v['overlaps']]);orig=int(times[0])
 ex=[]
 for (it,t),v in sorted(windows.items(),key=lambda kv:kv[1]['start']-kv[1]['ready'],reverse=True)[:5]:
  ex.append({'iteration':it+1,'producer_task':t,'producer_type':v['type'],'assigned_worker':v['worker'],'guaranteed_ready_to_start_us':(v['start']-v['ready'])/1e3,'time_with_polling_consumers_us':sum(y-x for x,y in v['overlaps'])/1e3,'waiting_consumer_count':v['waiting_consumer_count'],'ready_before_own_poll_us':max(0,v['poll_start']-v['ready'])/1e3,'own_poll_after_ready_us':max(0,v['poll_end']-max(v['ready'],v['poll_start']))/1e3,'own_barrier_after_ready_us':max(0,v['barrier_end']-max(v['ready'],v['barrier_start']))/1e3,'ready_ms_from_first_graph':(v['ready']-orig)/1e6,'start_ms_from_first_graph':(v['start']-orig)/1e6})
 old=json.load(open(f.with_name(f.stem+'-producer-progress.json')));assert abs(consumer_total/96/1e6-old['consumer_wait_with_local_ready_unstarted_producer_ms'])<1e-6
 r={'gpus':n,'case':case,'rank':rank,'trial':b['trial'],'ready_to_start':dist(ds),'ready_before_own_poll':dist(before_poll),'fraction_ready_before_own_poll':sum(v>0 for v in before_poll)/len(before_poll),'mean_own_poll_after_ready_us':statistics.mean(own_poll)/1e3,'mean_own_barrier_after_ready_us':statistics.mean(own_barrier)/1e3,'overlap_per_producer':dist(over),'overlap_union_wall_ms':sum(y-x for x,y in wall)/1e6,'normalized_consumer_wait_ms':consumer_total/96/1e6,'examples':ex,'producer_type_counts':dict(collections.Counter(str(v['type'])for v in windows.values()))}
 f.with_name(f.stem+'-ready-producer-delays.json').write_text(json.dumps(r,indent=2)+'\n');rows.append(r)
 for e in ex:examples.append({k:r[k]for k in ['gpus','case','rank','trial']}|e)
 print(f.stem,r['ready_to_start'],flush=True)
summary={}
for n in [1,4]:
 for case in ['short','long']:
  rs=[x for x in rows if x['gpus']==n and x['case']==case]
  summary[f'{n}g-{case}']={'traces':len(rs),'mean_per_trace_median_ready_before_poll_us':statistics.mean(x['ready_before_own_poll']['median_us']for x in rs),'mean_per_trace_p95_ready_before_poll_us':statistics.mean(x['ready_before_own_poll']['p95_us']for x in rs),'max_ready_before_poll_us':max(x['ready_before_own_poll']['max_us']for x in rs),'mean_fraction_ready_before_poll':statistics.mean(x['fraction_ready_before_own_poll']for x in rs),'mean_unique_producers_per_trace':statistics.mean(x['ready_to_start']['count']for x in rs),'mean_per_trace_median_ready_to_start_us':statistics.mean(x['ready_to_start']['median_us']for x in rs),'per_trace_median_range_us':[min(x['ready_to_start']['median_us']for x in rs),max(x['ready_to_start']['median_us']for x in rs)],'mean_per_trace_p95_ready_to_start_us':statistics.mean(x['ready_to_start']['p95_us']for x in rs),'p95_range_us':[min(x['ready_to_start']['p95_us']for x in rs),max(x['ready_to_start']['p95_us']for x in rs)],'max_ready_to_start_us':max(x['ready_to_start']['max_us']for x in rs),'mean_union_wall_overlap_ms_per_rank':statistics.mean(x['overlap_union_wall_ms']for x in rs),'mean_normalized_consumer_wait_ms':statistics.mean(x['normalized_consumer_wait_ms']for x in rs)}
(P/'ready-producer-delay-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (P/'ready-producer-delay-examples.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=examples[0]);w.writeheader();w.writerows(examples)
print(json.dumps(summary,indent=2),flush=True)

"""Refine local-wait causes and distinguish baseline checks from detection tails."""
from pathlib import Path
import json,collections,numpy as np,csv,bisect
P=Path(__file__).resolve().parent;graphs={};rows=[]
def graph(n,case,rank):
 key=(n,case,rank)
 if key in graphs:return graphs[key]
 g=json.load(open(P/'graphs'/f'{"one"if n==1 else "four"}-{case}-task_graph_{rank}.json'));ts=g['all_tasks'];pr=collections.defaultdict(list);con=collections.defaultdict(list)
 for i,t in enumerate(ts[2:],2):pr[t['trigger_event']].append(i)
 for i,t in enumerate(ts[2:],2):
  if t['dependent_event']in pr:con[t['dependent_event']].append(i)
 groups=[(pr[dep],cc,','.join(map(str,sorted({ts[j]['task_type']for j in pr[dep]}))))for dep,cc in con.items()];types=np.array([t['task_type']for t in ts]);graphs[key]=(groups,types);return groups,types
for f in sorted(P.glob('[14]g-*-r?-t?.json')):
 base=json.load(open(f));n,case,rank,trial=base['gpus'],base['case'],base['rank'],base['trial'];dest=f.with_name(f.stem+'-refined.json')
 if dest.exists():rows.append(json.load(open(dest)));continue
 groups,types=graph(n,case,rank);a=np.load(f.with_name(f.stem+'-mapped.npz'))['tasks'];byprod=collections.Counter();already=0;detect=[];readysegments=[];blocked=[];latestdetail=[];origin=int(a[:,2:,0].min());tails=[]
 for pp,cc,ty in groups:
  lo=a[:,pp,4].max(axis=1);hi=a[:,pp,5].max(axis=1);st=a[:,cc,2];en=a[:,cc,3];pre=np.maximum(0,np.minimum(en,lo[:,None])-st)
  byprod[ty]+=int(pre.sum());already+=int(np.where(hi[:,None]<=st,en-st,0).sum());mask=(st<=lo[:,None])&(hi[:,None]<=en);detect.extend((en-hi[:,None])[mask].tolist())
  # Save ready windows and blocked heads for three longest explicit examples.
  for j,t in enumerate(cc):
   for it in range(len(a)):
    w=int(a[it,t,8]);rhi=int(hi[it]);cstart=int(a[it,t,0]);ps=int(st[it,j]);pend=int(en[it,j]);rlow=int(lo[it])
    if rhi<cstart:readysegments.append((rhi,cstart,w,it,t,pp))
    if ps<min(pend,rlow):blocked.append((ps,min(pend,rlow),w,it,t,pp))
 bw=collections.defaultdict(list)
 for x in blocked:bw[x[2]].append(x)
 for rr in bw.values():rr.sort()
 ends={w:[x[1]for x in rr]for w,rr in bw.items()};best=[]
 for rhi,cstart,w,it,t,pp in readysegments:
  rr=bw[w];k=bisect.bisect_right(ends[w],rhi)
  while k<len(rr)and rr[k][0]<cstart:
   x=rr[k];k+=1
   if (it,t)==(x[3],x[4]):continue
   left=max(rhi,x[0]);right=min(cstart,x[1]);dt=right-left
   if dt>0 and(len(best)<3 or dt>best[-1][0]):
    best.append((dt,{'duration_us':dt/1e3,'worker':w,'iteration':it+1,'blocked_head_task':x[4],'blocked_head_type':int(types[x[4]]),'ready_tail_task':t,'ready_tail_type':int(types[t]),'overlap_start_ms':(left-origin)/1e6,'overlap_end_ms':(right-origin)/1e6,'tail_ready_upper_ms':(rhi-origin)/1e6,'head_producer_signal_start_ms':(int(a[x[3],x[5],4].max())-origin)/1e6}));best.sort(key=lambda z:z[0],reverse=True);best=best[:3]
 d=np.array(detect);out={'gpus':n,'case':case,'rank':rank,'trial':trial,'local_unfinished_by_producer_type_ms':{k:v/96/1e6 for k,v in byprod.items()},'already_ready_at_poll_start_ms':already/96/1e6,'confirmed_ready_tail_ms':base['poll_confirmed_ready_tail_ms'],'became_definitely_ready_during_poll_count':len(d),'became_ready_detection_tail_ms':int(d.sum())/96/1e6,'became_ready_detection_tail_p50_us':float(np.percentile(d,50))/1e3,'became_ready_detection_tail_p95_us':float(np.percentile(d,95))/1e3,'became_ready_detection_tail_p99_us':float(np.percentile(d,99))/1e3,'largest_same_queue_examples':[x[1]for x in best]}
 assert abs(sum(out['local_unfinished_by_producer_type_ms'].values())-base['poll_local_unfinished_ms'])<1e-6
 assert out['already_ready_at_poll_start_ms']<=base['poll_confirmed_ready_tail_ms']+1e-6
 dest.write_text(json.dumps(out,indent=2)+'\n');rows.append(out);print(f.stem,'detection_p95_us',out['became_ready_detection_tail_p95_us'],'HOLmax_us',best[0][0]/1e3 if best else 0,flush=True)
(P/'refinement-progress.json').write_text(json.dumps({'traces':len(rows)},indent=2)+'\n')
print('Refined',len(rows),flush=True)

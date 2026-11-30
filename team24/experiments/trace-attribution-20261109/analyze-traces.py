"""Per-trace attribution with validated FIFO identities and interval bounds.
No GPU clock alignment, counterfactual speedup, or pure-network attribution.
"""
from pathlib import Path
import csv,tarfile,json,re,bisect,collections,statistics,time
import numpy as np
P=Path(__file__).resolve().parent
ARCH=P.parent/'multigpu-20261108/multigpu-20261108-01-evidence.tar.gz'
PH={1:'queue',2:'poll',3:'signal',30:'barrier',31:'send'}
# records: compute-start/end, poll-start/end, signal-start/end, barrier-start/end, worker,event_no
CSTART,CEND,PSTART,PEND,SSTART,SEND,BSTART,BEND,WORKER,EV=range(10)
def graph_info(case,ngpu,rank):
 g=json.load(open(P/'graphs'/f'{"one"if ngpu==1 else "four"}-{case}-task_graph_{rank}.json'))
 ts=g['all_tasks'];es=g['all_events'];typ=np.array([t['task_type']for t in ts]);N=len(ts)
 producers=collections.defaultdict(list)
 for i,t in enumerate(ts[2:],2):producers[t['trigger_event']].append(i)
 local={};remote=[];root=[];groups={}
 for i,t in enumerate(ts[2:],2):
  dep=t['dependent_event']
  if dep==9223372036854775806:root.append(i);continue
  gpu=(dep>>32)&0xffff;assert gpu==rank,(rank,i,gpu)
  if dep&0x1e00000000000000:remote.append(i);continue
  pp=producers[dep];assert pp and len(pp)==es[dep&0xffffffff]['num_triggers'],(i,dep,pp)
  assert all(2<=j<i for j in pp);local[i]=pp;groups[dep]=pp
 return {'tasks':ts,'events':es,'types':typ,'N':N,'local':local,'remote':set(remote),'root':root,'groups':groups}
G={}
for case in ['short','long']:
 for n in [1,4]:
  for rank in range(n):G[case,n,rank]=graph_info(case,n,rank)
print('Graphs validated',flush=True)
def summary_dist(a):
 a=np.asarray(a,dtype=np.int64)
 return {'count':len(a),'p50_us':float(np.percentile(a,50))/1e3,'p95_us':float(np.percentile(a,95))/1e3,'p99_us':float(np.percentile(a,99))/1e3,'max_us':int(a.max())/1e3}if len(a)else{'count':0}
def coexist(ready,blocked,workers):
 # sorted interval sweep. All readiness is local and definitely released.
 changes=[]
 for a,b,w,it,t in ready:
  if a<b:changes.extend([(a,1,0),(b,-1,0)])
 for a,b,w,it,t in blocked:
  if a<b:changes.extend([(a,0,1),(b,0,-1)])
 changes.sort();last=None;rr=bb=0;wall=pair=0;runs=[];runstart=None
 for t,dr,db in changes:
  if last is not None and t>last:
   active=rr>0 and bb>0
   if active:
    wall+=t-last;pair+=(t-last)*min(rr,bb)
    if runstart is None:runstart=last
   elif runstart is not None:runs.append(last-runstart);runstart=None
  rr+=dr;bb+=db;last=t
 if runstart is not None:runs.append(last-runstart)
 assert rr==bb==0
 # Same-queue ready tail versus definitely blocked head.
 bw=collections.defaultdict(list)
 for x in blocked:bw[x[2]].append(x)
 for rs in bw.values():rs.sort()
 ends={w:[x[1]for x in rs]for w,rs in bw.items()};ints=[]
 for a,b,w,it,task in ready:
  rs=bw[w];k=bisect.bisect_right(ends[w],a)
  while k<len(rs)and rs[k][0]<b:
   x=rs[k]
   if (it,task)!=(x[3],x[4]):
    lo=max(a,x[0]);hi=min(b,x[1])
    if lo<hi:ints.append((lo,hi))
   k+=1
 merged=[]
 for a,b in sorted(ints):
  if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
  else:merged.append([a,b])
 return {'ready_with_local_blocked_wall_ms':wall/1e6,'ready_blocked_pair_worker_ms':pair/workers/1e6,'coexist_windows':len(runs),'coexist_window_median_us':statistics.median(runs)/1e3 if runs else 0,'same_queue_hol_intersections':len(ints),'same_queue_hol_wall_ms':sum(b-a for a,b in merged)/1e6}
results=[];started=time.time()
with tarfile.open(ARCH,'r|gz')as tar:
 for m in tar:
  hit=re.search(r'/(short|long)/profiled/assigned(?:\.rank([0-3]))?\.trial-(0[0-4])\.csv$',m.name)
  if not hit:continue
  case,rank,tr=hit.groups();ngpu=1 if '/one-gpu-control/'in m.name else 4;rank=int(rank or 0);trial=int(tr)+1;g=G[case,ngpu,rank]
  cache=P/f'{ngpu}g-{case}-r{rank}-t{trial}.json'
  if cache.exists():results.append(json.load(open(cache)));print('cached',cache.name,flush=True);continue
  counts=collections.Counter();states={w:{}for w in range(96)};records={w:[]for w in range(96)};markers=[];life=[];schevents=[];workerlife=0;phaseends={};q=[]
  rd=csv.reader(line.decode('utf8')for line in tar.extractfile(m));h=next(rd);idx={k:h.index(k)for k in ['actor','block_id','warp_group','event_id','event_no','event_type','start_ns','end_ns']}
  for r in rd:
   actor=r[idx['actor']];n=int(r[idx['event_no']]);a=int(r[idx['start_ns']]);b=int(r[idx['end_ns']]);w=int(r[idx['block_id']]);kind=int(r[idx['event_type']]);assert b>=a
   if n in [0,4]:life.extend([a,b])
   if actor=='scheduler':
    if n==5:counts['scheduler_queue']+=b-a
    elif n==6:counts['scheduler_processing']+=b-a
    continue
   if actor!='worker':continue
   if n==0:workerlife+=b-a;continue
   if n==29:markers.append((a,w));continue
   if kind!=0:continue
   assert a>=phaseends.get(w,a);phaseends[w]=b
   counts['compute'if 8<=n<=28 else PH[n]]+=b-a
   st=states[w]
   if n==1:q.append((a,b,w))
   elif n==2:st['poll']=(a,b)
   elif n==30:st['barrier']=(a,b)
   elif 8<=n<=28 or n==31:
    assert 'poll'in st and 'barrier'in st
    records[w].append([a,b,*st.pop('poll'),0,0,*st.pop('barrier'),w,n])
   elif n==3:
    if records[w]and records[w][-1][SSTART]==0:records[w][-1][SSTART:SEND+1]=[a,b]
  markers.sort();niter=len(markers);assert niter in [7,17];origin=min(life);span=max(life)-origin
  times=[x[0]for x in markers];N=g['N'];mapped=np.zeros((niter,N,10),dtype=np.int64);nextw=[2*s for s in range(48)];expected={}
  for it,(tm,w)in enumerate(markers):
   sid=w//2;assert nextw[sid]==w,(ngpu,case,rank,trial,it,'begin rotation');nextw[sid]^=1;qs=[[]for w in range(96)]
   for s in range(48):
    for base in range(2,N,96):
     for j in [2*s,2*s+1]:
      t=base+j
      if t<N:qs[nextw[s]].append(t);nextw[s]^=1
   for w in range(96):expected[it,w]=qs[w]
  for w,rs in records.items():
   arr=np.array(rs,dtype=np.int64);its=np.searchsorted(times,arr[:,CSTART],side='right')-1
   for it in range(niter):
    obs=arr[its==it];ids=expected[it,w];assert len(obs)==len(ids),(m.name,it,w,len(obs),len(ids));assert np.all(obs[:,SSTART]>0)
    ty=np.where(obs[:,EV]==31,301,obs[:,EV]+93);assert np.array_equal(ty,g['types'][ids]),(m.name,'types');mapped[it,ids]=obs
  assert np.all(mapped[:,2:,CSTART]>0);assert np.all(mapped[:,2:,CEND]<=mapped[:,2:,SSTART])
  np.savez_compressed(P/f'{ngpu}g-{case}-r{rank}-t{trial}-mapped.npz',tasks=mapped,times=np.array(times),types=g['types'])
  localpre=localamb=localpost=remote=rootpoll=0;ready=[];blocked=[];tails=[];tailbytype=collections.Counter();postvals=[];readystart=[];readytailnum=0;cohort_ratios=[];finishspreads=[];duration_spreads=[];latestdurationlong=0;cohorts=0;cp=0
  cp_bytype=collections.Counter();localonly=collections.Counter()
  # Unique local fan-in groups, not duplicated once per consumer.
  for it in range(niter):
   boundcache={};dpcache={}
   ar=mapped[it];dp=np.zeros(N,dtype=np.int64);prev=np.full(N,-1,dtype=np.int32)
   for task in range(2,N):
    pp=g['local'].get(task,[]);dur=ar[task,CEND]-ar[task,CSTART]
    if pp:
     dep=g['tasks'][task]['dependent_event']
     if dep not in dpcache:dpcache[dep]=max(pp,key=lambda t:dp[t])
     j=dpcache[dep];dp[task]=dp[j]+dur;prev[task]=j
    else:dp[task]=dur
   end=int(np.argmax(dp));cp+=int(dp[end]);cur=end
   while cur>=2:cp_bytype[int(g['types'][cur])]+=int(ar[cur,CEND]-ar[cur,CSTART]);cur=int(prev[cur])
   for dep,pp in g['groups'].items():
    if len(pp)<2:continue
    starts=ar[pp,CSTART];ends=ar[pp,CEND];ds=ends-starts;med=float(np.median(ds));cohort_ratios.append(float(ds.max()/med));finishspreads.append(int(ends.max()-ends.min()));duration_spreads.append(int(ds.max()-ds.min()));j=int(np.argmax(ends));latestdurationlong+=int(ds[j]>med);cohorts+=1
   for t in range(2,N):
    r=ar[t];a,b=int(r[PSTART]),int(r[PEND]);dt=b-a
    if t in g['local']:
     pp=g['local'][t];dep=g['tasks'][t]['dependent_event']
     if dep not in boundcache:
      lo=int(ar[pp,SSTART].max());hi=int(ar[pp,SEND].max());j=max(pp,key=lambda j:ar[j,SSTART]);second=max((int(ar[k,SEND])for k in pp if k!=j),default=0);boundcache[dep]=(lo,hi,j,second)
     lo,hi,j,second=boundcache[dep];assert int(r[CSTART])>=lo,(m.name,t,'dependency order')
     pre=max(0,min(b,lo)-a);post=max(0,b-max(a,hi));amb=dt-pre-post;assert amb>=0
     localpre+=pre;localpost+=post;localamb+=amb;postvals.append(post);readystart.append(max(0,int(r[CSTART])-max(a,hi)))
     if hi<int(r[CSTART]):ready.append((hi,int(r[CSTART]),int(r[WORKER]),it,t))
     if pre:blocked.append((a,min(b,lo),int(r[WORKER]),it,t))
     if post>0:readytailnum+=1
     if len(pp)>1:
      tail=max(0,min(b,int(ar[j,SSTART]))-max(a,second));tails.append(tail);tailbytype[int(g['types'][j])]+=tail
    elif t in g['remote']:remote+=dt
    else:rootpoll+=dt
  allpoll=counts['poll'];controlpoll=allpoll-localpre-localpost-localamb-remote-rootpoll;assert controlpoll>=0
  work=counts['compute']+counts['send'];other=span-sum(counts[k]for k in ['compute','send','poll','barrier','queue','signal'])/96;assert other>=0
  # Global-loop CP is not established here: sum local-graph CP per rank is safe
  # because that rank's graph executions are sequential. Remote constraints relaxed.
  assert all(mapped[it,2:,CEND].max()<=mapped[it+1,2:,CSTART].min()for it in range(niter-1))
  cp=max(cp,0);assert cp<=span+1e-6
  vals={'gpus':ngpu,'case':case,'rank':rank,'trial':trial,'graph_executions':niter,'mapped_tasks':niter*(N-2),'span_ms':span/1e6,'work_bound_ms':work/96/1e6,'gap_to_work_ms':(span-work/96)/1e6,'local_relaxed_chain_ms':cp/1e6,'gap_to_local_tighter_bound_ms':(span-max(work/96,cp))/1e6,'compute_ms':counts['compute']/96/1e6,'send_ms':counts['send']/96/1e6,'poll_ms':allpoll/96/1e6,'poll_local_unfinished_ms':localpre/96/1e6,'poll_local_release_envelope_ms':localamb/96/1e6,'poll_confirmed_ready_tail_ms':localpost/96/1e6,'poll_remote_unresolved_ms':remote/96/1e6,'poll_root_ms':rootpoll/96/1e6,'poll_control_ms':controlpoll/96/1e6,'barrier_ms':counts['barrier']/96/1e6,'queue_ms':counts['queue']/96/1e6,'signal_ms':counts['signal']/96/1e6,'other_ms':other/1e6,'last_local_producer_tail_ms':sum(tails)/96/1e6,'last_producer_tail_by_type_ms':{str(k):v/96/1e6 for k,v in tailbytype.items()},'confirmed_ready_poll_distribution':summary_dist(postvals),'confirmed_ready_to_compute_distribution':summary_dist(readystart),'local_fanin_finish_spread':summary_dist(finishspreads),'local_fanin_duration_spread':summary_dist(duration_spreads),'fanin_max_to_median_duration_p50':float(np.median(cohort_ratios)),'fanin_max_to_median_duration_p95':float(np.percentile(cohort_ratios,95)),'latest_finisher_longer_than_cohort_median_fraction':latestdurationlong/cohorts,'local_chain_task_types_ms':{str(k):v/1e6 for k,v in cp_bytype.items()},'scheduler_processing_ms_per_warp':counts['scheduler_processing']/48/1e6,'scheduler_queue_ms_per_warp':counts['scheduler_queue']/48/1e6,**coexist(ready,blocked,96)}
  assert abs(vals['gap_to_work_ms']-sum(vals[k]for k in ['poll_ms','barrier_ms','queue_ms','signal_ms','other_ms']))<1e-6
  assert abs(vals['poll_ms']-sum(vals[k]for k in ['poll_local_unfinished_ms','poll_local_release_envelope_ms','poll_confirmed_ready_tail_ms','poll_remote_unresolved_ms','poll_root_ms','poll_control_ms']))<1e-6
  cache.write_text(json.dumps(vals,indent=2)+'\n');results.append(vals);print(ngpu,case,rank,trial,'mapped',vals['mapped_tasks'],'gap',round(vals['gap_to_work_ms'],3),'readytail',round(vals['poll_confirmed_ready_tail_ms'],3),'HOL',vals['same_queue_hol_intersections'],'elapsed',round(time.time()-started),flush=True)
  del mapped,records,ready,blocked
assert len(results)==50,len(results)
keys=[k for k,v in results[0].items()if not isinstance(v,(dict,list))]
with (P/'per-trace-attribution.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r[k]for k in keys}for r in results)
means={}
for ng in [1,4]:
 for case in ['short','long']:
  rs=[r for r in results if r['gpus']==ng and r['case']==case];means[f'{ng}g-{case}']={k:statistics.mean(r[k]for r in rs)for k in keys if k not in ['gpus','case','rank','trial']};means[f'{ng}g-{case}']['traces']=len(rs)
(P/'attribution-summary.json').write_text(json.dumps({'scope':'50 newly captured Nov8–9 traces; no timestamp subtraction across GPUs','means':means,'per_trace_files':'[1|4]g-[short|long]-rR-tT.json','limitations':['Task identities reconstructed using validated captured FIFO dispatch; all counts, types, dependencies and sequential iteration checks pass.','Local unfinished wait is necessary under observed producer progress, not irreducible under a changed schedule.','Confirmed-ready polling tails include counter checks, nanosleep, timer costs and other local transition cost. They are not pure scheduler latency or predicted speedup.','Remote-signal polling has no producer-release timestamp on the same clock and remains causally unresolved.','Local chain bound relaxes remote edges. It is valid per rank, not a validated full multi-GPU critical path.','Last-producer tail is a subset of local unfinished polling, not additive, and may reflect late starts as well as long tasks.','Ready/blocked coexistence is union wall time on one GPU; rank values must not be summed as elapsed application time. It is not a speedup bound.','Queue and signaling timers mix useful runtime work with waiting; no separate global readiness-scan marker exists.']},indent=2)+'\n')
print(json.dumps(means,indent=2),flush=True)

"""Describe a concrete unfinished-producer witness for each local blocked poll.
Latest signaling-start chooses a producer known to be unfinished throughout
this interval. Its queued state is not automatically bad scheduling.
"""
from pathlib import Path
import json,collections,numpy as np,csv
P=Path(__file__).resolve().parent;graphs={};rows=[]
for f in sorted(P.glob('[14]g-*-r?-t?.json')):
 b=json.load(open(f));n,case,rank=b['gpus'],b['case'],b['rank'];key=(n,case,rank)
 if key not in graphs:
  g=json.load(open(P/'graphs'/f'{"one"if n==1 else "four"}-{case}-task_graph_{rank}.json'));ts=g['all_tasks'];pr=collections.defaultdict(list);cs=collections.defaultdict(list)
  for t,x in enumerate(ts[2:],2):pr[x['trigger_event']].append(t)
  for t,x in enumerate(ts[2:],2):
   if x['dependent_event']in pr:cs[x['dependent_event']].append(t)
  graphs[key]=(cs,pr,[t['dependent_event']for t in ts],[t['task_type']for t in ts])
 cs,pr,deps,types=graphs[key];zz=np.load(f.with_name(f.stem+'-mapped.npz'));a=zz['tasks'];times=zz['times'];c=collections.Counter();bytype=collections.defaultdict(collections.Counter)
 for dep,cc in cs.items():
  pp=pr[dep];lo=a[:,pp,4].max(axis=1);j=np.array(pp)[a[:,pp,4].argmax(axis=1)];it=np.arange(len(a));pstart=a[it,j,0];pend=a[it,j,1];st=a[:,cc,2];en=np.minimum(a[:,cc,3],lo[:,None]);
  notstarted=np.maximum(0,np.minimum(en,pstart[:,None])-st);running=np.maximum(0,np.minimum(en,pend[:,None])-np.maximum(st,pstart[:,None]));after=np.maximum(0,en-np.maximum(st,pend[:,None]));
  c['last_producer_not_started_ns']+=int(notstarted.sum());c['last_producer_running_ns']+=int(running.sum());c['last_producer_pre_signal_gap_ns']+=int(after.sum())
  for it,jj in enumerate(j):
   pp2=pr.get(deps[jj],[]);ready=int(a[it,pp2,5].max())if pp2 else (int(times[it])if deps[jj]==9223372036854775806 else None)
   if ready is not None:
    readyqueued=int(np.maximum(0,np.minimum(en[it],pstart[it])-np.maximum(st[it],ready)).sum());c['consumer_wait_with_local_ready_unstarted_producer_ns']+=readyqueued
   ty=str(types[jj]);bytype[ty]['not_started_ns']+=int(notstarted[it].sum());bytype[ty]['running_ns']+=int(running[it].sum())
 vals={k.removesuffix('_ns')+'_ms':v/96/1e6 for k,v in c.items()};assert abs(sum(vals[k]for k in ['last_producer_not_started_ms','last_producer_running_ms','last_producer_pre_signal_gap_ms'])-b['poll_local_unfinished_ms'])<1e-6
 out={'gpus':n,'case':case,'rank':rank,'trial':b['trial'],**vals,'by_type':{k:{kk.removesuffix('_ns')+'_ms':v/96/1e6 for kk,v in vv.items()}for k,vv in bytype.items()}}
 f.with_name(f.stem+'-producer-progress.json').write_text(json.dumps(out,indent=2)+'\n');rows.append(out);print(f.stem,flush=True)
keys=[k for k in rows[0]if k!='by_type']
with (P/'producer-progress.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r[k]for k in keys}for r in rows)
print('Completed',len(rows),flush=True)

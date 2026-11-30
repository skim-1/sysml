import pathlib,os,csv,json,collections,statistics
root=pathlib.Path(os.environ['PSCRATCH'])/'team24-mpk/runs/multigpu-20261108-01'
out={};rows=[]
for case in ['short','long']:
 p=root/'one-gpu-control'/case/'profiled';g=json.load(open(p/'task_graph_0.json'));expected=collections.Counter(t['task_type']for t in g['all_tasks']if t['task_type']>=101)
 for trial in range(5):
  phases=collections.Counter();types=collections.Counter();last={};origin=None;end=None;niter=0
  for r in csv.DictReader(open(p/f'assigned.trial-{trial:02d}.csv')):
   n=int(r['event_no']);a=int(r['start_ns']);b=int(r['end_ns']);assert b>=a
   if n in (0,4):origin=a if origin is None else min(origin,a);end=b if end is None else max(end,b)
   if r['actor']!='worker':continue
   if n==29:niter+=1
   if int(r['event_type'])!=0 or n in (0,29):continue
   w=int(r['block_id']);assert a>=last.get(w,a);last[w]=b
   if 8<=n<=28:phases['compute']+=b-a;types[n+93]+=1
   elif n==31:phases['communication_task']+=b-a;types[301]+=1
   else:phases[{1:'queue_load',2:'dependency_poll',3:'completion_signal',30:'block_barrier'}[n]]+=b-a
  assert types==collections.Counter({k:v*niter for k,v in expected.items()})
  norm={k:phases[k]/96/1e6 for k in ['compute','communication_task','dependency_poll','block_barrier','queue_load','completion_signal']}
  span=(end-origin)/1e6;norm['other']=span-sum(norm.values());assert norm['other']>=0
  rows.append({'case':case,'trial':trial+1,'actor_span_ms':span,**norm})
 out[case]={k:statistics.mean(r[k]for r in rows if r['case']==case)for k in rows[-1]if k not in ['case','trial']}
(root/'one-gpu-control-phases.json').write_text(json.dumps({'means':out,'trials':rows},indent=2)+'\n')
print(json.dumps(out),flush=True)

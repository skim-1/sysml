"""Assigned-profiler per-block accounting; GPU clocks are never cross-aligned.
Ranges are recorded by the unmodified leepoly/sm-profiler. Event7 is a nested
local-readiness marker, excluded from additive parent phase totals.
"""
from pathlib import Path
from collections import Counter
import csv,json,sys,math,numpy as np
root=Path(sys.argv[1]);reports=[]
for folder in sorted(root.glob('profile-*')):
 if not(folder/'output.json').exists():continue
 meta=json.loads((folder/'compiled/kernel_metadata_rank0.json').read_text());W=meta['num_workers'];S=meta['num_local_schedulers']//4;L=meta.get('lending_blocks',0)
 dynamic=meta['runtime_policy'] in ('dynamic','dynamic_sync','dynamic_state')
 for rank in range(4):
  path=folder/f'assigned.rank{rank}.trial-00.csv'
  if not path.exists():continue
  phases=Counter();scheduler=Counter();state=[{} for _ in range(W)];busy=np.zeros(W);last=np.zeros(W,dtype=np.int64);first=np.full(W,np.iinfo(np.int64).max);types=Counter();lifes=[];origin=None;timeline=np.zeros((W,4096),np.uint8);dt=50000
  classified=Counter();nrows=0
  with path.open() as f:
   for row in csv.DictReader(f):
    a=int(row['start_ns']);b=int(row['end_ns']);num=int(row['event_no']);kind=int(row['event_type']);assert b>=a
    if origin is None:origin=a
    if num in (0,4):lifes.extend((a,b))
    if row['actor']=='scheduler':
     if kind==0:scheduler[num]+=b-a
     continue
    if row['actor']!='worker':continue
    physical=int(row['block_id']);w=physical-(S-L) if dynamic and physical>=W-L else physical
    assert 0<=w<W,(folder.name,physical,w,W,S,L)
    if num==29:
     if 'poll' in state[w]:classified['control']+=state[w].pop('poll')[1]-state[w]['poll_start']
     continue
    if kind!=0 or num==0:continue
    st=state[w];dur=b-a;nrows+=1
    if num==7:
     st['guard']=dur;phases['local_guard_child']+=dur;code=7
    elif num==1:phases['queue_load']+=dur;code=1
    elif num==2:
     phases['dependency_poll']+=dur;st['poll']=(a,b);st['poll_start']=a;st['guard']=0;code=2
    elif num==30:phases['block_barrier']+=dur;code=3
    elif num==3:phases['completion_signaling']+=dur;code=6
    elif 8<=num<=28 or num==31:
     key='communication' if num==31 else 'compute';phases[key]+=dur;code=5 if num==31 else 4
     busy[w]+=dur;first[w]=min(first[w],a);last[w]=max(last[w],b);types[301 if num==31 else num+93]+=1
     assert 'poll' in st,(folder.name,rank,w,num)
     ps,pe=st.pop('poll');guard=st.pop('guard',0)
     if num==14:
      assert guard<=pe-ps
      classified['local_guard']+=guard;classified['remote_reduction_poll']+=pe-ps-guard
     else:classified['other_local_dependency_poll']+=pe-ps
    else:continue
    lo=max(0,math.ceil((a-origin)/dt-.5));hi=max(lo,math.ceil((b-origin)/dt-.5))
    if hi>timeline.shape[1]:timeline=np.pad(timeline,((0,0),(0,max(hi-timeline.shape[1],timeline.shape[1]))))
    timeline[w,lo:hi]=code
  graph=json.loads((folder/'compiled'/f'task_graph_rank{rank}.json').read_text());expected=Counter(t['task_type'] for t in graph['all_tasks'][2:]);passes=[types[k]//v for k,v in expected.items()];assert len(set(passes))==1 and all(types[k]==expected[k]*passes[0] for k in expected)
  span=max(lifes)-min(lifes);work=phases['compute']+phases['communication'];bound=work/W;additive=sum(phases[k] for k in ['queue_load','dependency_poll','block_barrier','completion_signaling'])/W
  result={'case':folder.name,'rank':rank,'workers':W,'schedulers':S,'loans':L,'passes':passes[0],'trace_actor_span_ms':span/1e6,'work_bound_ms':bound/1e6,'work_bound_gap_ms':(span-bound)/1e6,'unclassified_ms_per_worker':(span-bound-additive)/1e6,'phases_ms_per_worker':{k:v/W/1e6 for k,v in phases.items()},'dependency_poll_detail_ms_per_worker':{k:v/W/1e6 for k,v in classified.items()},'scheduler_ms_per_warp':{str(k):v/(4*S)/1e6 for k,v in scheduler.items()},'worker_task_time_ms_min_median_max':[float(x) for x in np.quantile(busy/1e6,[0,.5,1])],'worker_last_compute_finish_spread_ms':float((last.max()-last.min())/1e6),'compute_types_and_counts_match_graph':True,'timeline_sampling_us':dt/1000,'limit':'Fixed measured task durations. Parent poll includes child local guard: do not add both. Dispatch ranges overlap worker phases; do not add scheduler time to wall gap. Timelines sample short events; use CSV for exact ranges.'}
  stream_mode=meta.get('static_stream_mode',0)
  if stream_mode==2:assert not scheduler,(folder.name,rank,'Unexpected scheduler ranges in direct-stream capture')
  result['configured_scheduler_slots']=S
  result['active_scheduler_blocks']=0 if stream_mode==2 else S
  result['queue_phase_interpretation']='Includes root/stop admission and batch preparation plus descriptor staging' if stream_mode==2 else 'Original queue wait and descriptor staging'
  reports.append(result);columns=min(timeline.shape[1],math.ceil((max(lifes)-origin)/dt)+1);np.savez_compressed(folder/f'block-timeline-rank{rank}.npz',states=timeline[:,:columns],sample_ns=dt,origin_ns=origin)
  print('PROFILE_ANALYZED',folder.name,rank,flush=True)
(root/'profile-accounting.json').write_text(json.dumps(reports,indent=2)+'\n')

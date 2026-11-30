"""Read-only prerequisites for a future bounded32-bit LOCAL counter path.
Remote NVSHMEM counters must retain64-bit accesses. No implementation here.
"""
from pathlib import Path
from collections import defaultdict,Counter
import json,sys
source=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True);INVALID=0x7ffffffffffffffe;TAG=0x1e00000000000000
key=lambda e:((e>>32)&0xffff,e&0xffffffff)
graphs=[json.loads((source/f'task_graph_rank{r}.json').read_text()) for r in range(4)]
writers=defaultdict(set);local_reads=set();remote_reads=set();guards=set()
for rank,g in enumerate(graphs):
 prior={}
 for tid,t in enumerate(g['all_tasks'][1:],1):
  e=t['trigger_event']
  if e!=INVALID:
   assert bool(e&TAG) or key(e)[0]==rank
   writers[key(e)].add(bool(e&TAG))
  dep=t['dependent_event']
  if dep!=INVALID:
   if dep&TAG:remote_reads.add(key(dep))
   else:assert key(dep)[0]==rank;local_reads.add(key(dep))
  if t['task_type']==107:
   x=t['inputs'][0];guard=prior[x['base_ptr'],x['offset']];assert not(guard&TAG) and key(guard)[0]==rank;guards.add(key(guard));local_reads.add(key(guard))
  if t['task_type']!=301:
   for x in t['outputs'] or []:prior[x['base_ptr'],x['offset']]=e
mixed=[k for k,s in writers.items() if len(s)>1]
wrong_local=[k for k in local_reads if writers[k]!={False}]
wrong_remote=[k for k in remote_reads if writers[k]!={True}]
rows=[];MAX_EPOCHS=119
for rank,g in enumerate(graphs):
 local=[i for (r,i),s in writers.items() if r==rank and s=={False}]
 maximum=max(g['all_events'][i]['num_triggers'] for i in local)
 rows.append(dict(rank=rank,local_writer_events=len(local),remote_writer_events=sum(r==rank and s=={True} for (r,i),s in writers.items()),maximum_local_triggers=maximum,epoch_bound=MAX_EPOCHS,maximum_local_count_bound=maximum*MAX_EPOCHS,fits_uint32=maximum*MAX_EPOCHS<2**32))
report=dict(source=str(source),mixed_width_writer_keys=mixed,local_read_keys_with_wrong_or_absent_writer_class=wrong_local,remote_read_keys_with_wrong_or_absent_writer_class=wrong_remote,local_reduction_guard_keys=len(guards),ranks=rows,prerequisites_pass=not(mixed or wrong_local or wrong_remote) and all(r['fits_uint32'] for r in rows),limits=['This audits graph identities and a119epoch bound only,not all runtime accesssites or PTX memoryordering.','A futureimplementation mustchange EVERYconcurrent localcounter load and atomic update to32bits together;64-bitremoteNVSHMEM and32-bitlocalupdates mustnever overlap one physical counter.','Physical slots canremain64bits with upperhalfzeroed before persistentexecution,and64-bitdiagnosticcopies onlyafter execution finishes.','Hostguard mustverify the epoch/trigger bound for everyactualgraph;no wraparound assumptions from this example alone.','NoGPUimplementation or speedup measurement exists.'])
(out/'counter-width-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

from pathlib import Path
import json,subprocess,sys
p=Path(sys.argv[1]);binary=sys.argv[2];output=Path(sys.argv[3]);rows=[];INVALID=0x7ffffffffffffffe
for rank in range(4):
 g=json.loads((p/f'task_graph_rank{rank}.json').read_text());tasks=g['all_tasks'];events=g['all_events'];aux=[INVALID]*len(tasks);writers={}
 for tid,t in enumerate(tasks):
  if t['task_type']==107:
   x=t['inputs'][0];aux[tid]=writers[x['base_ptr'],x['offset']]
  if t['task_type']!=301:
   for x in t['outputs'] or []:writers[x['base_ptr'],x['offset']]=t['trigger_event']
 lines=[f'{len(tasks)} {len(events)} {rank}']+[f'{e["event_type"]} {e["num_triggers"]}' for e in events]
 lines += [f'{t["dependent_event"]} {t["trigger_event"]} {aux[i]}' for i,t in enumerate(tasks)]
 count=int(subprocess.check_output([binary],input='\n'.join(lines)+'\n',text=True))
 assert count==4709
 rows.append(dict(rank=rank,actual_cpp_proof_passed=True,eligible_events=count))
output.write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))

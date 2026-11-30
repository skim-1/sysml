"""Read-only baseline chain audit: no inference that phase sums are savings."""
from pathlib import Path
from collections import Counter
import csv,json,sys,numpy as np
p=Path(sys.argv[1]);baseline=p.parent/'ring-index-20261124-32/profile-reference'
graphs=[json.loads((baseline/'compiled'/f'task_graph_rank{r}.json').read_text()) for r in range(4)]
timing=[]
for rank in range(4):
 with np.load(baseline/f'task-timings-rank{rank}.npz') as a:timing.append(a['timing'])
path=list(csv.DictReader((baseline/'global-chain-tasks.csv').open()));counts=Counter();times=Counter();types=Counter()
for row in path:
 rank,epoch,tid=int(row['rank']),int(row['epoch'])-1,int(row['task_id']);g=graphs[rank];task=g['all_tasks'][tid];event=task['trigger_event'];index=event&0xffffffff
 single=event!=0x7ffffffffffffffe and not(event&0x1e00000000000000) and ((event>>32)&0xffff)==rank and 1<index<len(g['all_events'])-1 and g['all_events'][index]['num_triggers']==1
 kind='eligible_single_producer' if single else 'other';counts[kind]+=1
 t=timing[rank];times[kind]+=int(t[5,epoch,tid]-t[4,epoch,tid])/1e6
 if single:types[task['task_type']]+=1
result=dict(baseline=str(baseline),selected_compute_chain_tasks=len(path),chain_task_counts=dict(counts),recorded_signaling_ms_on_selected_chain=dict(times),eligible_chain_task_type_counts=dict(types),limits=['A chain selected by compute-only durations, not a measured full-latency critical path.','Recorded signaling ranges include profiling/bookkeeping and may overlap subsequent dependent work.','Sums are descriptive phase accounting, not serial recoverable latency or a speedup bound.','Eligible events are on this tested baseline graph; actual host proof is separately checked in each candidate initialization.'])
(p/'baseline-chain-signaling-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

"""Compare the eight attention producers at the highlighted dependency gate."""
from pathlib import Path
import csv,json,statistics
p=Path(__file__).resolve().parent;g=json.loads((p/'task_graph_0.json').read_text());ts=g['all_tasks']
r=list(csv.DictReader((p/'mapped-compute-tasks.csv').open()))
ids=[i for i,t in enumerate(ts)if t['trigger_event']==12];assert ids==list(range(107,115))
assert len({(ts[i]['task_type'],ts[i]['variant_id'],ts[i]['request_id'])for i in ids})==1
out={'gate_event':12,'producer_task_ids':ids,'dependent_task_ids':[i for i,t in enumerate(ts)if t['dependent_event']==12],'interpretation':'Completion spread includes different task starts and compute durations, not pure task-duration skew. This gate is an example, not an exhaustive skew study.','iterations':[]}
for it in range(1,8):
 a=[{k:int(v) for k,v in x.items()}for x in r if int(x['iteration'])==it and int(x['task_id'])in ids];assert len(a)==8
 dur=[x['duration_ns']for x in a];end=[x['end_ns']for x in a];start=[x['start_ns']for x in a]
 out['iterations'].append({'iteration':it,'duration_min_ns':min(dur),'duration_median_ns':statistics.median(dur),'duration_max_ns':max(dur),'compute_finish_spread_ns':max(end)-min(end),'compute_start_spread_ns':max(start)-min(start)})
(p/'task-skew.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['iterations'][1],indent=2))

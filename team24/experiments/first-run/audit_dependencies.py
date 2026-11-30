"""Verify the layer-0 attention barrier without guessing a trace/task mapping."""
import json
from pathlib import Path
p=Path(__file__).resolve().parent
x=json.loads((p/'task_graph_0.json').read_text())
tasks=x['all_tasks'];events=x['all_events']
attention=[i for i,t in enumerate(tasks) if t['task_type']==116 and any('layer_0_' in a['base_ptr'] for a in t.get('inputs') or [])]
assert len(attention)==8
assert {tasks[i]['trigger_event'] for i in attention}=={12}
e=events[12]
assert e['num_triggers']==8
following=list(range(e['first_task_id'],e['last_task_id']))
assert following==list(range(115,179))
assert {tasks[i]['task_type'] for i in following}=={108}
assert {tasks[i]['dependent_event'] for i in following}=={12}
result={'layer0_attention_task_ids':attention,'completion_event':12,'completion_event_required_triggers':8,'downstream_task_ids_inclusive':[115,178],'downstream_task_count':64,'downstream_task_type':108,'conclusion':'The static graph contains an eight-attention-task barrier before 64 downstream tasks. This does not attribute measured idle time to that barrier.','critical_path_status':'Not computed: recorder event_no is a per-worker counter, not the graph task ID. Iteration identity and task ID are needed for reliable measured weights.'}
(p/'dependency_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))

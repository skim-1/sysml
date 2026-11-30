"""Read-only bounds check for a future descriptor-metadata candidate; not implemented."""
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);source=p.parent/'single-store-20261124-33/compile-control/compiled';rows=[]
for rank in range(4):
 g=json.loads((source/f'task_graph_rank{rank}.json').read_text());tasks=g['all_tasks'];events=g['all_events']
 rows.append(dict(rank=rank,max_event_trigger_count=max(e['num_triggers'] for e in events),max_variant_id=max(t.get('variant_id',0) for t in tasks),event_count=len(events),fits_uint8_counts_and_uint16_variant=all(0<=e['num_triggers']<=255 for e in events) and all(0<=t.get('variant_id',0)<=65535 for t in tasks)))
(p/'descriptor-pack-fit.json').write_text(json.dumps(dict(source=str(source),ranks=rows,status='Bounds analysis only; no packed descriptor implementation or GPU test yet',candidate='Use two spare bytes of the current variant word for immutable trigger/dependency counts, preserving task descriptor size and all later offsets. Must validate actual CPU/CUDA layout and all field consumers before testing.'),indent=2)+'\n');print(json.dumps(rows,indent=2))

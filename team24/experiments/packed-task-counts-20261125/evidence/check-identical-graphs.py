"""Exact per-rank graph validation; cache immutable compiled-file aliases.
Every distinct graph file is compared structurally. Repeated process cases load
identical frozen files via symlinks; these need not be parsed/sorted repeatedly.
"""
from pathlib import Path
from collections import Counter
import hashlib,json,sys
p=Path(sys.argv[1]);refpath=p/'compile-reference/compiled'
refs=[json.loads((refpath/f'task_graph_rank{r}.json').read_text()) for r in range(4)]
digests=[hashlib.sha256(json.dumps(g,sort_keys=True,separators=(',',':')).encode()).hexdigest() for g in refs]
cache={};rows=[]
for folder in sorted(p.iterdir()):
 if not folder.is_dir() or not(folder/'output.json').exists():continue
 output=json.loads((folder/'output.json').read_text())
 for rank in range(4):
  f=(folder/'compiled'/f'task_graph_rank{rank}.json').resolve();stat=f.stat();key=(rank,str(f),stat.st_size,stat.st_mtime_ns)
  if key not in cache:
   graph=json.loads(f.read_text());assert graph==refs[rank],(folder.name,rank,'Task graph changed')
   cache[key]=dict(graph_sha256=digests[rank],tasks=len(graph['all_tasks']),events=len(graph['all_events']),task_type_counts=dict(Counter(t['task_type'] for t in graph['all_tasks'])))
  meta=json.loads((folder/'compiled'/f'kernel_metadata_rank{rank}.json').read_text())
  assert meta['num_workers']==output['num_workers']==100
  assert meta.get('lm_head_partitions',meta['num_workers'])==output['lm_head_partitions']==100
  rows.append(dict(case=folder.name,rank=rank,workers=100,head_partitions=100,exactly_matches_reference_graph=True,**cache[key]))
if '--self-test-existing' in sys.argv[2:]:
 assert json.loads(json.dumps(rows))==json.loads((p/'identical-task-graphs.json').read_text()),'Cached checker differs from prior full parse result'
 print('SELF_TEST_PASS:',len(rows),'exact records match the previous uncached checker')
else:
 (p/'identical-task-graphs.json').write_text(json.dumps(rows,indent=2)+'\n')
 print('EXACT_GRAPH_MATCHES',len(rows),'rank/configurations;',len(cache),'distinct frozen files checked')

from pathlib import Path
from collections import defaultdict
import json,sys,numpy as np
parent=Path(sys.argv[1]);out=Path(sys.argv[2]);lat=json.loads((parent/'latency-summary.json').read_text());correct=json.loads((parent/'correctness-analysis.json').read_text());groups=defaultdict(list)
for row in lat:
 if not row['case'].startswith('repeat-'):continue
 folder=parent/row['case'];cfg=json.loads((folder/'case-config.json').read_text());rr=[r for r in correct['rank_trials'] if r['case']==row['case']]
 if not rr or int((folder/'exit-code.txt').read_text())!=0:continue
 okay=all(r['matches_fifo'] and r['counter_mismatch_count']==0 and r['bad_partial_count']==0 and len(r.get('same_prefix_comparison',{}))==4 and all(x['mismatching_elements']==0 for x in r['same_prefix_comparison'].values()) for r in rr)
 if not okay:continue
 key=tuple(cfg[k] for k in ['policy','schedulers','loans','batch','stable']);groups[key].append((row,cfg,folder))
assert groups,'No valid confirmed reference available'
key=min(groups,key=lambda k:np.median([x[0]['median_max_rank_ms'] for x in groups[k]]));row,cfg,folder=groups[key][0];ref=dict(cfg,compiled=str((folder/'compiled').resolve()),process_medians_ms=[x[0]['median_max_rank_ms'] for x in groups[key]],selection_rule='Lowest median process-median among numerically valid holdout configurations; independently compare polling optimizations in new processes.')
(out/'reference.json').write_text(json.dumps(ref,indent=2)+'\n')
(out/'reference.tsv').write_text(f"{cfg['policy']} {cfg['schedulers']} {cfg['loans']} {cfg['batch']} {cfg['stable']} {ref['compiled']}\n")
print(json.dumps(ref,indent=2))

from pathlib import Path
from collections import Counter
import json,sys
p=Path(sys.argv[1]);ref=list(map(int,sys.argv[3].split(','))) if len(sys.argv)>3 else json.loads((p/'1-fifo-w96-sync0/output.json').read_text())['token_ids'];result={'reference_tokens':ref,'diagnostic_only':True,'cases':{}}
for f in sorted(p.iterdir()):
 if not f.is_dir() or not (f/'exit-code.txt').exists():continue
 d={'exit_code':int((f/'exit-code.txt').read_text()),'ranks':[]};result['cases'][f.name]=d
 for rank in range(4):
  path=f/f'rank{rank}.trials.json'
  if not path.exists():continue
  trials=json.loads(path.read_text())['trials'];tokens=[t['token_ids_by_request'][0] for t in trials]
  d['ranks'].append({'rank':rank,'trials':len(trials),'tokens':tokens,'mismatches_vs_fifo':[i for i,x in enumerate(tokens) if x!=ref], 'unique_outputs':dict(Counter(','.join(map(str,x)) for x in tokens)),'role_stats':[t.get('runtime_stats',{}) for t in trials]})
(p/'diagnostics-summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:{'exit_code':v['exit_code'],'mismatch_trials_by_rank':{r['rank']:r['mismatches_vs_fifo'] for r in v['ranks']}} for k,v in result['cases'].items()},indent=2))

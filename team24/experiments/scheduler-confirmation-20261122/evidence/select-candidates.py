from pathlib import Path
import json,sys,numpy as np
p=Path(sys.argv[1]);correct=json.loads((p/'correctness-analysis.json').read_text());lat=json.loads((p/'latency-summary.json').read_text());valid=[]
for row in lat:
 folder=p/row['case']
 if not folder.name.startswith('compile-'):continue
 rr=[r for r in correct['rank_trials'] if r['case']==folder.name]
 okay=bool(rr) and int((folder/'exit-code.txt').read_text())==0
 for r in rr:
  okay &= r['matches_fifo'] and r['counter_mismatch_count']==0 and r['bad_partial_count']==0
  comp=r.get('same_prefix_comparison',{});okay &= len(comp)==4 and all(v['mismatching_elements']==0 for v in comp.values())
 cfg=json.loads((folder/'case-config.json').read_text());cfg.update(row);cfg['numerically_valid']=bool(okay)
 if okay:valid.append(cfg)
base=next(x for x in valid if x['name']=='compile-baseline')
others=sorted([x for x in valid if x['name']!='compile-baseline'],key=lambda x:x['median_max_rank_ms'])
assert len(others)>=2,'Need two numerically valid alternatives for holdout comparisons'
selection={'baseline':base,'candidate1':others[0],'candidate2':others[1],'all_valid':valid,'rule':'Choose fastest two numerically valid alternatives from screen; confirm on new processes, not these selection samples.'}
(p/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
with (p/'selected.tsv').open('w') as f:
 for key in ['baseline','candidate1','candidate2']:
  c=selection[key];f.write(f"{key} {c['policy']} {c['schedulers']} {c['loans']} {c['batch']} {c['stable']} {p/c['name']/'compiled'}\n")
print(json.dumps({k:selection[k] for k in ['baseline','candidate1','candidate2']},indent=2))

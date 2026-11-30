from pathlib import Path
import json,sys
p=Path(sys.argv[1]);lat=json.loads((p/'latency-summary.json').read_text());cor=json.loads((p/'correctness-analysis.json').read_text());valid=[]
for row in lat:
 if row['case'] not in ['compile-static104','compile-static106','compile-dynamic104','compile-dynamic102']:continue
 rr=[r for r in cor['rank_trials'] if r['case']==row['case']]
 if rr and all(r['matches_fifo'] and r['counter_mismatch_count']==0 and r['bad_partial_count']==0 and len(r.get('same_prefix_comparison',{}))==4 and all(x['mismatching_elements']==0 for x in r['same_prefix_comparison'].values()) for r in rr):valid.append(row)
assert valid,'No numerically valid final-round candidate'
best=min(valid,key=lambda r:r['median_max_rank_ms']);cfg=json.loads((p/best['case']/'case-config.json').read_text())
(p/'fast.tsv').write_text(f"{cfg['workers']} {cfg['schedulers']} {cfg['loans']} {cfg['policy']} {p/best['case']/'compiled'}\n")
(p/'fast-selection.json').write_text(json.dumps(dict(best,configuration=cfg),indent=2)+'\n');print(best)

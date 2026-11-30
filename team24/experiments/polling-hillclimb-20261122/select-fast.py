from pathlib import Path
import sys,json
p=Path(sys.argv[1]);lat=json.loads((p/'latency-summary.json').read_text());cor=json.loads((p/'correctness-analysis.json').read_text());valid=[]
for row in lat:
 if row['case'] not in ['compile-sleep','compile-signals','compile-both']:continue
 rr=[r for r in cor['rank_trials'] if r['case']==row['case']]
 if rr and all(r['matches_fifo'] and r['counter_mismatch_count']==0 and r['bad_partial_count']==0 and len(r.get('same_prefix_comparison',{}))==4 and all(x['mismatching_elements']==0 for x in r['same_prefix_comparison'].values()) for r in rr):valid.append(row)
assert valid,'All polling/signaling candidates failed correctness'
best=min(valid,key=lambda r:r['median_max_rank_ms']);sleep=1 if best['case'] in ['compile-sleep','compile-both'] else 0;signals=1 if best['case'] in ['compile-signals','compile-both'] else 0
(p/'fast.tsv').write_text(f"{sleep} {signals} {p/best['case']/'compiled'}\n");(p/'fast-selection.json').write_text(json.dumps(best,indent=2)+'\n');print(best)

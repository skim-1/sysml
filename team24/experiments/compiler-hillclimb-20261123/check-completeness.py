from pathlib import Path
import json,sys
p=Path(sys.argv[1]);order='reference candidate candidate reference reference candidate candidate reference reference candidate candidate reference'.split()
names=['compile-reference','screen-math','screen-communication','screen-reductions']+[f'repeat-{i}-{x}' for i,x in enumerate(order,1)]
for name in names:
    folder=p/name;assert (folder/'exit-code.txt').read_text().strip()=='0',name
    for r in range(4):
        trials=json.loads((folder/f'rank{r}.trials.json').read_text())['trials']
        assert len(trials)==40 and sum(t['measured'] for t in trials)==30,name
rows=json.loads((p/'correctness-analysis.json').read_text())['rank_trials']
assert len(rows)>=2560
for r in rows:
    assert r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count']
    assert not r['attention_reduction_mismatching_elements'] and not r['mlp_reduction_mismatching_elements']
    assert len(r['same_prefix_comparison'])==4 and all(v['mismatching_elements']==0 for v in r['same_prefix_comparison'].values())
(p/'completeness-validation.json').write_text(json.dumps(dict(untraced_processes=16,fresh_paired_blocks=6,
    measured_holdout_invocations=360,all_planned_untraced_cases_present_and_numerically_valid=True),indent=2)+'\n')
print('PASS: four screens and six fresh pairs, numerical checks valid')

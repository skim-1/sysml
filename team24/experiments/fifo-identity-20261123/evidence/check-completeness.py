from pathlib import Path
import json,sys
root=Path(sys.argv[1]);order='reference sync state split unified unified split state sync reference state reference unified sync split'.split()
names=[f'repeat-{i}-{kind}' for i,kind in enumerate(order,1)]
names+=['compile-reference','compile-sync','compile-state','compile-split','compile-unified','active-anchor']
for name in names:
    p=root/name
    assert (p/'exit-code.txt').read_text().strip()=='0',name
    for rank in range(4):
        t=json.loads((p/f'rank{rank}.trials.json').read_text())['trials']
        assert len(t)==40 and sum(r['measured'] for r in t)==30,name
checks=json.loads((root/'correctness-analysis.json').read_text())['rank_trials']
assert len(checks)>=3360
assert all(r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count']
           and not r['attention_reduction_mismatching_elements'] and not r['mlp_reduction_mismatching_elements']
           and len(r.get('same_prefix_comparison',{}))==4
           and all(v['mismatching_elements']==0 for v in r['same_prefix_comparison'].values()) for r in checks)
(root/'completeness-validation.json').write_text(json.dumps(dict(planned_untraced_processes=21,
    completed_untraced_processes=21,fresh_processes_per_control=3,measured_holdout_invocations=450,
    all_planned_cases_present_and_numerically_valid=True),indent=2)+'\n')
print('PASS: all six screens/anchor and fifteen fresh holdouts present and numerically valid')

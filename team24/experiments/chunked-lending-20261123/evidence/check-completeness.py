"""Fail a nominally successful batch if any planned holdout was missed."""
from pathlib import Path
import json,sys
root=Path(sys.argv[1])
order='reference whole fast fast whole reference whole reference fast reference fast whole'.split()
expected=[f'repeat-{i}-{kind}' for i,kind in enumerate(order,1)]
expected+=['compile-reference','compile-whole','compile-chunk4','compile-chunk16','compile-chunk64']
for name in expected:
    p=root/name
    assert (p/'exit-code.txt').read_text().strip()=='0',name
    for rank in range(4):
        records=json.loads((p/f'rank{rank}.trials.json').read_text())['trials']
        assert len(records)==40 and sum(r['measured'] for r in records)==30,name
checks=json.loads((root/'correctness-analysis.json').read_text())['rank_trials']
assert len(checks)>=17*40*4
assert all(r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count']
           and len(r.get('same_prefix_comparison',{}))==4
           and all(v['mismatching_elements']==0 for v in r['same_prefix_comparison'].values()) for r in checks)
result=dict(planned_untraced_processes=17,completed_untraced_processes=len(expected),
            holdout_processes_per_arm=4,measured_holdout_invocations=360,
            all_planned_cases_present_and_numerically_valid=True)
(root/'completeness-validation.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS: all five screens and twelve fresh holdouts present and numerically valid')

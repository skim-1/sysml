"""Screening selects a candidate; separate fresh paired runs judge its benefit."""
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);summary=json.loads((p/'latency-summary.json').read_text())
rows=[r for r in summary if r['case'].startswith('screen-')]
assert len(rows)==3 and all(r['measured_invocations']==30 and r['incorrect_invocations']==0 for r in rows)
checks=json.loads((p/'correctness-analysis.json').read_text())['rank_trials']
for r in checks:
    assert r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count']
    assert not r['attention_reduction_mismatching_elements'] and not r['mlp_reduction_mismatching_elements']
    assert len(r['same_prefix_comparison'])==4 and all(v['mismatching_elements']==0 for v in r['same_prefix_comparison'].values())
winner=min(rows,key=lambda r:(r['median_max_rank_ms'],r['case']))
chosen=winner['case'].removeprefix('screen-')
(p/'selected-name.txt').write_text(chosen+'\n')
(p/'screening-selection.json').write_text(json.dumps(dict(selected=chosen,rule='Minimum per-process median across three prespecified schedule families; all must pass numerical checks',
    screening=rows,limitation='Selection data are excluded from fresh paired latency comparison; no benefit required or claimed at screening'),indent=2)+'\n')
print('Selected for independent comparison:',chosen)

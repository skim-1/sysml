"""Fail incomplete validation runs instead of summarizing a partial loop."""
from pathlib import Path
import json
import sys

root = Path(sys.argv[1])
order = (root / 'order.tsv').read_text().splitlines()
plan = json.loads((root / 'validation-plan.json').read_text())
assert order == [kind for pair in plan['orders'] for kind in pair]
assert len(order) == 2 * plan['pairs'] == 16
expected = ['compile-reference'] + [f'repeat-{i}-{kind}' for i, kind in enumerate(order, 1)]
for name in expected:
    folder = root / name
    assert (folder / 'output.json').exists(), (name, 'missing output')
    assert (folder / 'exit-code.txt').read_text().strip() == '0', (name, 'failed process')
    for rank in range(4):
        trials = json.loads((folder / f'rank{rank}.trials.json').read_text())['trials']
        assert len(trials) == plan['warmups_per_process'] + plan['measured_invocations_per_process']
        assert sum(t['measured'] for t in trials) == plan['measured_invocations_per_process']
print('COMPLETE: all 16 planned holdouts plus anchor, all four rank records')

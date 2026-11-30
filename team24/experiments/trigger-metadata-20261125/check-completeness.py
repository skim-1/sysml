from pathlib import Path
import json,sys
p=Path(sys.argv[1]);names=['compile-reference','compile-parent','legacy-store','compile-control','compile-hoist','compile-atomic','compile-store','compile-readonly']
names += [f'mechanism-{i}-{k}' for i,k in enumerate('control hoist atomic store readonly readonly store atomic hoist control'.split(),1)]
names += [f'repeat-{i}-{k}' for i,k in enumerate(('reference candidate candidate reference '*6).split(),1)]
for name in names:
 f=p/name;assert (f/'exit-code.txt').read_text().strip()=='0',name
 for rank in range(4):
  t=json.loads((f/f'rank{rank}.trials.json').read_text())['trials'];assert len(t)==40 and sum(r['measured'] for r in t)==30,name
assert json.loads((p/'runtime-config-validation.json').read_text())['all_numerical_and_config_checks_pass']
(p/'completeness-validation.json').write_text(json.dumps(dict(untraced_processes=42,fresh_pairs=12,measured_confirmation_invocations=720,planned_runs_completed=True),indent=2)+'\n')
print('PASS: all 42 bare processes and twelve fresh pairs complete')

from pathlib import Path
import json,sys
p=Path(sys.argv[1]);names=['compile-reference','compile-parent','compile-control','compile-warp32','compile-warp128','compile-serial32']
names += [f'mechanism-{i}-{k}' for i,k in enumerate('control warp32 serial32 warp128 warp128 serial32 warp32 control'.split(),1)]
names += [f'repeat-{i}-{k}' for i,k in enumerate('reference candidate candidate reference reference candidate candidate reference reference candidate candidate reference'.split(),1)]
for name in names:
 f=p/name;assert (f/'exit-code.txt').read_text().strip()=='0',name
 for rank in range(4):
  t=json.loads((f/f'rank{rank}.trials.json').read_text())['trials'];assert len(t)==40 and sum(r['measured'] for r in t)==30,name
assert json.loads((p/'runtime-config-validation.json').read_text())['all_numerical_and_config_checks_pass']
(p/'completeness-validation.json').write_text(json.dumps(dict(untraced_processes=26,fresh_pairs=6,measured_confirmation_invocations=360,planned_runs_completed=True),indent=2)+'\n')
print('PASS: all 26 bare processes and six fresh pairs complete')

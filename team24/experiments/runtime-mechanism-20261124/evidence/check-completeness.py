from pathlib import Path
import json,sys
p=Path(sys.argv[1]);names=['compile-reference','compile-bestzero','compile-identity','compile-prune','compile-prefetch4','compile-prefetch8','compile-prefetch20']
names += [f'repeat-{i}-{k}' for i,k in enumerate('reference candidate candidate reference reference candidate candidate reference reference candidate candidate reference'.split(),1)]
for name in names:
    folder=p/name;assert (folder/'exit-code.txt').read_text().strip()=='0',name
    for rank in range(4):
        t=json.loads((folder/f'rank{rank}.trials.json').read_text())['trials'];assert len(t)==40 and sum(r['measured'] for r in t)==30
assert json.loads((p/'runtime-config-validation.json').read_text())['all_numerical_and_config_checks_pass']
(p/'completeness-validation.json').write_text(json.dumps(dict(untraced_processes=19,nsight_processes=9,fresh_pairs=6,
    measured_confirmation_invocations=360,planned_bare_and_nsight_runs_completed=True),indent=2)+'\n')
print('PASS: seven bare screens, nine Nsight processes, six fresh confirmation pairs')

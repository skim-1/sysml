from pathlib import Path
import json,sys
p=Path(sys.argv[1]);audit=json.loads((p/'preflight-code-audit.json').read_text());candidates=audit['eligible_candidates'];assert candidates,'No generated-code change to test'
initial_names=['compile-reference','compile-parent','compile-control']+['compile-'+r['name'] for r in candidates]
assert len(initial_names)==len(set(initial_names)),('Duplicate case directories',initial_names)
control=dict(name='control',mask=64);order=[control]+candidates+list(reversed(candidates))+[control]
(p/'effective-candidates.txt').write_text(''.join(f"{r['name']}:{r['mask']}\n" for r in candidates))
(p/'effective-screen-order.txt').write_text(''.join(f"{r['name']}:{r['mask']}\n" for r in order))
(p/'effective-plan.json').write_text(json.dumps(dict(candidates=candidates,screen_order=order,untraced_processes=29+3*len(candidates),expected_rank_trial_checks=(29+3*len(candidates))*160+88,filter='Only preflight instruction-stream equivalence used; no timing data used. Rank-zero compilation audit used to prioritize distinct candidates.'),indent=2)+'\n');print('Distinct candidates selected before any GPU timings:',candidates)

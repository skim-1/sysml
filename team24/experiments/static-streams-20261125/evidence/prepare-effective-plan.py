from pathlib import Path
import json,sys
p=Path(sys.argv[1]);audit=json.loads((p/'preflight-code-audit.json').read_text());candidates=[dict(name='stable',mask=1),dict(name='stream',mask=2)];assert candidates,'No generated-code change to test'
initial_names=['compile-reference','compile-parent','compile-control']+['compile-'+r['name'] for r in candidates]
assert len(initial_names)==len(set(initial_names)),('Duplicate case directories',initial_names)
control=dict(name='control',mask=0);order=[control]+candidates+list(reversed(candidates))+[control]
(p/'effective-candidates.txt').write_text(''.join(f"{r['name']}:{r['mask']}\n" for r in candidates))
(p/'effective-screen-order.txt').write_text(''.join(f"{r['name']}:{r['mask']}\n" for r in order))
(p/'effective-plan.json').write_text(json.dumps(dict(candidates=candidates,screen_order=order,untraced_processes=29+3*len(candidates),expected_rank_trial_checks=(29+3*len(candidates))*160+132,filter='Both stable-root queue control and direct stream retained to separate assignment from queue removal; no timing data used.'),indent=2)+'\n');print('Distinct candidates selected before any GPU timings:',candidates)

"""Regression-check extended analysis on a retained real incumbent capture.
The fixture owns all output paths; retained source traces are read-only symlinks.
"""
from pathlib import Path
import json,shutil,subprocess,sys
p=Path(sys.argv[1]);origin=p.parent/'poll-backoff-20261125-46';fixture=p/'analysis-control-fixture';assert not fixture.exists()
fixture.mkdir();case=fixture/'profile-reference';case.mkdir();prior=origin/'profile-reference'
(case/'compiled').symlink_to(prior/'compiled',target_is_directory=True)
shutil.copy2(prior/'output.json',case/'output.json')
for rank in range(4):
 (case/f'assigned.rank{rank}.trial-00.csv').symlink_to(prior/f'assigned.rank{rank}.trial-00.csv')
 shutil.copy2(prior/f'task-timings-rank{rank}.npz',case/f'task-timings-rank{rank}.npz')
shutil.copy2(p/'analyze-wait-causes.py',fixture/'analyze-wait-causes.py')
subprocess.run([sys.executable,str(p/'analyze-profile.py'),str(fixture)],check=True)
subprocess.run([sys.executable,str(p/'analyze-compute-bounds.py'),str(fixture)],check=True)
rows=json.loads((fixture/'profile-accounting.json').read_text());old={r['rank']:r for r in json.loads((origin/'profile-accounting.json').read_text()) if r['case']=='profile-reference'}
assert len(rows)==4
for row in rows:
 for key,value in old[row['rank']].items():assert row[key]==value,(row['rank'],key)
 assert row['active_scheduler_blocks']==row['configured_scheduler_slots']==8
bounds=json.loads((fixture/'wait-causes-and-global-bounds.json').read_text());expected=[r for r in json.loads((origin/'wait-causes-and-global-bounds.json').read_text()) if r['case']=='profile-reference'];assert bounds==expected
(p/'analysis-control-validation.json').write_text(json.dumps(dict(real_capture=str(prior),all_existing_accounting_fields_match=True,all_existing_compute_bounds_match=True,ranks=4,passes=17,fixture=str(fixture),limit='Regression of legacy analysis only;doesnot validate direct-stream GPU execution.'),indent=2)+'\n')
print('PASS: every legacy accounting field and all compute/FIFO bounds match retained real incumbent capture')

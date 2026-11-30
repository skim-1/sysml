"""Download compact evidence after a run; preserve large raw traces remotely."""
from pathlib import Path
import re
import subprocess
import sys
import tarfile

name = sys.argv[1]
assert re.fullmatch(r'[a-z0-9-]+-\d+', name)
socket = sys.argv[2] if len(sys.argv) > 2 else '/tmp/team24-mpk-runtime-v9'
folder = Path(__file__).resolve().parents[1] / name.rsplit('-', 1)[0]
folder.mkdir(exist_ok=True)
remote_base = '/pscratch/sd/r/rb895/team24-mpk/runs'
script = '''from pathlib import Path
import tarfile
p=Path(BASE)/NAME;path=p.parent/(p.name+'-compact-evidence.tar.gz')
with tarfile.open(path,'w:gz') as out:
 for f in p.iterdir():
  if f.is_file() and (f.suffix in ['.json','.py','.sh','.log','.tsv','.txt','.csv','.md'] or f.name=='executed-source-overlay.tar.gz'):
   out.add(f,arcname=f.name)
  elif f.is_dir() and f.name not in ['source','__pycache__','preflight','preflight-invalid-include','source-preview']:
   for child in f.iterdir():
    if child.is_file() and (child.name in ['case-config.json','output.json','run.log','exit-code.txt','gpu-state.txt','global-chain-tasks.csv','fifo-chain-tasks.csv'] or child.name.endswith('.scheduler.json') or child.name.endswith('.trials.json') or child.name.endswith('.validation.json') or child.name.endswith('.nsys-rep') or (child.suffix=='.npz' and child.name.startswith('block-timeline-'))):
     out.add(child,arcname=str(child.relative_to(p)))
 failed=p/'failed-confirmation-attempt'
 if failed.exists():
  for f in failed.rglob('*'):
   if f.is_file() and f.suffix in ['.json','.log','.txt']:out.add(f,arcname=str(f.relative_to(p)))
 interrupted=p/'interrupted-profile-attempt/reason.json'
 if interrupted.exists():out.add(interrupted,arcname=str(interrupted.relative_to(p)))
print(path.stat().st_size)
'''
script = f'BASE={remote_base!r}\nNAME={name!r}\n' + script
subprocess.run(['ssh', '-S', socket, '-o', 'BatchMode=yes', 'rb895@perlmutter.nersc.gov', 'python3 -'],
               input=script, text=True, check=True)
archive = folder / 'compact-evidence.tar.gz'
subprocess.run(['scp', '-o', 'BatchMode=yes', '-o', f'ControlPath={socket}',
                f'rb895@perlmutter.nersc.gov:{remote_base}/{name}-compact-evidence.tar.gz', str(archive)], check=True)
with tarfile.open(archive) as compressed:
    compressed.extractall(folder / 'evidence', filter='data')
for filename in ['latency-summary.json', 'correctness-analysis.json', 'profile-accounting.json',
                 'fast-selection.json', 'source-sha256.json', 'executed-source-overlay.tar.gz',
                 'wait-causes-and-global-bounds.json', 'local-chain-bounds.json', 'identical-task-graphs.json',
                 'holdout-summary.json','runtime-config-validation.json','completeness-validation.json',
                 'profile-ownership-validation.json','compiler-resource-audit.json','static-sass-comparison.json',
                 'nsight-mechanism.json','nsight-invocations.csv','execution-context.json','validated-parent.json',
                 'screening-selection.json','selected-name.txt','parent.json','exit-code.txt','effective-plan.json','generated-width-validation.json','control-stream-differences.json','counter-access-site-inventory.json','parent-source-validation.json','publication-validation.json','publication-build.json']:
    saved = folder / 'evidence' / filename
    if saved.exists():
        (folder / filename).write_bytes(saved.read_bytes())
print('Saved compact evidence:', folder)

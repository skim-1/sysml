"""Record exact source and reused/new library hashes without changing source."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tarfile

root = Path(sys.argv[1])
prior = root.parent / 'worker-capacity-20261122-20'
files = list(json.loads((prior / 'source-sha256.json').read_text())['source'])
files.append('include/mirage/persistent_kernel/unified_lending.cuh')
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
report = dict(source={name: digest(root / 'source' / name) for name in files})
profiler = root.parents[1] / 'sm-profiler'
report['assigned_profiler_commit'] = subprocess.check_output(['git', '-C', str(profiler), 'rev-parse', 'HEAD'], universal_newlines=True).strip()
report['assigned_profiler_git_status'] = subprocess.check_output(['git', '-C', str(profiler), 'status', '--porcelain'], universal_newlines=True)
assert report['assigned_profiler_commit'] == '71fb1c1629ded75ada34422951f264aa2f3a0832'
assert not report['assigned_profiler_git_status']
report['libraries'] = []
for folder in sorted(root.iterdir()):
    compiled = folder / 'compiled'
    if not folder.is_dir() or not compiled.is_dir(): continue
    for library in sorted(compiled.glob('mpk_launcher_rank*.so')):
        report['libraries'].append(dict(case=folder.name, path=str(library.resolve()), sha256=digest(library)))
report['submitted_script_sha256'] = digest(root / 'submitted-script.sh')
report['local_driver_sha256'] = digest(root / 'run-unified.sh')
report['raw_assigned_profiler_csv'] = []
for trace in sorted(root.glob('profile-*/assigned.rank*.trial-00.csv')):
    h = hashlib.sha256()
    with trace.open('rb') as stream:
        for data in iter(lambda: stream.read(1024*1024), b''): h.update(data)
    report['raw_assigned_profiler_csv'].append(dict(path=str(trace), bytes=trace.stat().st_size, sha256=h.hexdigest()))
assert len(report['raw_assigned_profiler_csv']) == 8
with tarfile.open(root / 'executed-source-overlay.tar.gz', 'w:gz') as archive:
    for name in files: archive.add(root / 'source' / name, arcname=name)
(root / 'source-sha256.json').write_text(json.dumps(report, indent=2) + '\n')
print('Saved source overlay, profiler identity, script hashes and', len(report['libraries']), 'library hashes.')

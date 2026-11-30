#!/bin/bash
set -eo pipefail
cd /Users/ravnoorbedi/Documents/Codex/2026-11-04/the-in-kernel-operating-system-scheduler
socket=/tmp/team24-mpk-runtime-v11
remote=/pscratch/sd/r/rb895/team24-mpk/runs/single-store-20261124-33
while ! ssh -S "$socket" -o BatchMode=yes rb895@perlmutter.nersc.gov "test -f '$remote/postprocess-exit-code.txt'";do sleep 15;done
ssh -S "$socket" -o BatchMode=yes rb895@perlmutter.nersc.gov "test \"\$(cat '$remote/exit-code.txt')\" = 0 && test \"\$(cat '$remote/postprocess-exit-code.txt')\" = 0 && /pscratch/sd/r/rb895/team24-mpk/env/bin/python '$remote/freeze-evidence.py' '$remote'"
work/plot-env/bin/python outputs/single-store-20261124/collect-evidence.py single-store-20261124-33 "$socket"
work/plot-env/bin/python - <<'PY'
from pathlib import Path
import json,hashlib,tarfile,difflib
p=Path('outputs/single-store-20261124')
with tarfile.open(p/'executed-source-overlay.tar.gz') as t:t.extractall(p/'executed-source',filter='data')
files=json.loads((p/'source-sha256.json').read_text())['source'];assert len(files)==17
for name,digest in files.items():assert hashlib.sha256((p/'executed-source'/name).read_bytes()).hexdigest()==digest
assert len(json.loads((p/'correctness-analysis.json').read_text())['rank_trials'])==5208
for name in ['executed-driver.sh','proof-validation.json','real-graph-proof-validation.json','preflight-compile-validation.json','baseline-chain-signaling-audit.json','shared-counter-runs-audit.json','compute-bounds-self-test.log']:
 (p/name).write_bytes((p/'evidence'/name).read_bytes())
parts=[];base=Path('outputs/ring-index-20261124/executed-source')
for name in files:
 a=(base/name).read_text() if(base/name).exists() else '';b=(p/'executed-source'/name).read_text()
 parts.extend(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='ring-index-source/'+name,tofile='single-store-source/'+name))
(p/'code-changes.patch').write_text(''.join(parts));print('Verified source hashes, full check count and source patch')
PY
work/plot-env/bin/python outputs/single-store-20261124/plot-timelines.py outputs/single-store-20261124
work/plot-env/bin/python outputs/single-store-20261124/write-report.py outputs/single-store-20261124
work/plot-env/bin/python outputs/single-store-20261124/build-bundle.py outputs/single-store-20261124
work/plot-env/bin/python outputs/summarize-hillclimb.py

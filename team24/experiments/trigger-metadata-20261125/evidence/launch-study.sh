#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/trigger-metadata-20261125-34
py=/pscratch/sd/r/rb895/team24-mpk/env/bin/python
source /pscratch/sd/r/rb895/team24-mpk/activate-multigpu.sh >/dev/null 2>&1
if squeue -u rb895 -h -o '%j' | grep -q '^team24-';then echo 'A Team24 allocation is already active';exit 1;fi
"$py" - "$run" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);a=json.loads((p/'preflight/validation.json').read_text())
assert len(a)==5 and all(r['compile_passed'] for r in a)
assert 'SELF_TEST_PASS' in (p/'graph-checker-selftest.log').read_text()
assert json.loads((p/'parent-source-validation.json').read_text())['parent_immutable']
assert not(p/'exit-code.txt').exists(),'Do not restart an existing study in place'
PY
exec salloc -A m4999_g -C gpu -q interactive -N 1 --gpus=4 --cpus-per-task=128 -t 01:30:00 -J team24-trigger-metadata srun -N 1 -n 1 --gpus=4 --cpus-per-task=128 bash "$run/run-allocation.sh"

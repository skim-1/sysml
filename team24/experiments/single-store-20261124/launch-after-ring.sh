#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/single-store-20261124-33
py=/pscratch/sd/r/rb895/team24-mpk/env/bin/python
source /pscratch/sd/r/rb895/team24-mpk/activate-multigpu.sh >/dev/null 2>&1
if squeue -j 61946119 -h -o '%i' 2>/dev/null | grep -q 61946119;then echo 'Prior allocation still active';exit 1;fi
"$py" - "$run" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);r=json.loads((p/'preflight/validation.json').read_text());assert len(r)==3 and all(x['compile_passed'] for x in r)
assert all(x['eligible_events']==4709 for x in json.loads((p/'real-graph-proof-validation.json').read_text()))
PY
exec salloc -A m4999_g -C gpu -q interactive -N 1 --gpus=4 --cpus-per-task=128 -t 01:30:00 -J team24-single-store srun -N 1 -n 1 --gpus=4 --cpus-per-task=128 bash "$run/run-allocation.sh"

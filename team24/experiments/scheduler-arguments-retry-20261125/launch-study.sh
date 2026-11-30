#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/scheduler-arguments-retry-20261125-52
source /pscratch/sd/r/rb895/team24-mpk/activate-multigpu.sh >/dev/null 2>&1
if squeue -u rb895 -h -o '%j' | grep -q '^team24-';then echo 'A Team24 allocation is already active';exit 1;fi
python - "$run" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);old=p.parent/'poll-backoff-20261125-46'
assert json.loads((old/'holdout-summary.json').read_text())['descriptive_95pct_t_interval_ms'][0]<=0,'Prioritize positive candidate replication'
assert (old/'exit-code.txt').read_text().strip()=='0'
a=json.loads((p/'preflight/validation.json').read_text());assert len(a)==4 and all(r['compile_passed'] for r in a)
assert json.loads((p/'effective-plan.json').read_text())['candidates']
assert not(p/'exit-code.txt').exists(),'Never restart a study in place'
PY
exec salloc -A m4999_g -C gpu -q interactive -N 1 --gpus=4 --cpus-per-task=128 -t 01:30:00 -J team24-scheduler-args srun -N 1 -n 1 --gpus=4 --cpus-per-task=128 bash "$run/run-allocation.sh"

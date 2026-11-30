#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/static-streams-20261125-48
source /pscratch/sd/r/rb895/team24-mpk/activate-multigpu.sh >/dev/null 2>&1
if squeue -u rb895 -h -o '%j' | grep -q '^team24-';then echo 'A Team24 allocation is already active';exit 1;fi
python - "$run" <<'PY'
from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1]);old=p.parent/'scheduler-arguments-retry-20261125-52'
assert json.loads((old/'holdout-summary.json').read_text())['descriptive_95pct_t_interval_ms'][0]<=0,'Prioritize positive candidate replication53'
assert (old/'exit-code.txt').read_text().strip()=='0'
# A rejected candidate's CPU trace analysis may overlap the next GPU study.
assert len(json.loads((old/'correctness-analysis.json').read_text())['rank_trials'])==5688
validation=json.loads((old/'runtime-config-validation.json').read_text())
assert validation['all_numerical_and_config_checks_pass'] and validation['checked_rank_trials']==5688
a=json.loads((p/'preflight/validation.json').read_text());assert len(a)==3 and all(r['compile_passed'] for r in a)
assert json.loads((p/'effective-plan.json').read_text())['expected_rank_trial_checks']==5732
fixture=json.loads((p/'analysis-control-validation.json').read_text())
assert fixture['all_existing_accounting_fields_match'] and fixture['all_existing_compute_bounds_match']
manifest=json.loads((p/'prepared-source-sha256.json').read_text())['source'];assert len(manifest)==18
for name,h in manifest.items():assert hashlib.sha256((p/'source'/name).read_bytes()).hexdigest()==h,name
assert not(p/'exit-code.txt').exists(),'Never restart a study in place'
PY
exec salloc -A m4999_g -C gpu -q interactive -N 1 --gpus=4 --cpus-per-task=128 -t 01:30:00 -J team24-static-stream srun -N 1 -n 1 --gpus=4 --cpus-per-task=128 bash "$run/run-allocation.sh"

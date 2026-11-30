#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/scheduler-arguments-retry-confirmation-20261125-53
source /pscratch/sd/r/rb895/team24-mpk/activate-multigpu.sh > /dev/null 2>&1
export TEAM24_ALLOCATION_END_EPOCH=$(date -d "$(scontrol show job "$SLURM_JOB_ID" -o | tr ' ' '\n' | sed -n 's/^EndTime=//p')" +%s)
export TEAM24_PORT_OFFSET=0
python - "$run" <<'PY'
import os,json,sys,socket,subprocess,time
from pathlib import Path
p=Path(sys.argv[1]);validation=json.loads((p.parent/'scheduler-arguments-retry-20261125-52/preflight/validation.json').read_text())
assert len(validation)==4 and all(r['compile_passed'] for r in validation)
(p/'executed-driver.sh').write_bytes((p/'run-study.sh').read_bytes())
(p/'execution-context.json').write_text(json.dumps(dict(allocation=int(os.environ['SLURM_JOB_ID']),node=socket.gethostname(),gpus=4,cpu_threads=128,mode='salloc/srun interactive; direct experiment command',driver='executed-driver.sh',allocation_end_epoch=int(os.environ['TEAM24_ALLOCATION_END_EPOCH']),recorded_epoch=time.time()),indent=2)+'\n')
(p/'allocation-slurm.txt').write_text(subprocess.check_output(['scontrol','show','job',os.environ['SLURM_JOB_ID'],'-o'],text=True))
with (p/'allocation-gpu.txt').open('w') as f:subprocess.run(['nvidia-smi','-q'],stdout=f,check=True)
PY
bash "$run/run-study.sh" > "$run/slurm-$SLURM_JOB_ID.log" 2>&1
printf 'Trigger metadata GPU study completed successfully\n'

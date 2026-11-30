#!/bin/bash
set -eo pipefail
base=/pscratch/sd/r/rb895/team24-mpk/runs
study29="$base/runtime-mechanism-20261124-29"
study30="$base/local-queue-study-20261124-30"
source /pscratch/sd/r/rb895/team24-mpk/activate-multigpu.sh >/dev/null 2>&1
export TEAM24_ALLOCATION_END_EPOCH=$(date -d "$(scontrol show job "$SLURM_JOB_ID" -o | tr ' ' '\n' | sed -n 's/^EndTime=//p')" +%s)
export TEAM24_PORT_OFFSET=0
python - "$study29" "$study30" <<'PY'
import os,sys,json,socket,subprocess,time
from pathlib import Path
info=subprocess.check_output(['scontrol','show','job',os.environ['SLURM_JOB_ID'],'-o'],text=True)
p=Path(sys.argv[1]);ctx=json.loads((p/'execution-context.json').read_text())
ctx.update(profile_allocation=int(os.environ['SLURM_JOB_ID']),profile_node=socket.gethostname(),profile_driver='profile-driver.sh',profile_allocation_end_epoch=int(os.environ['TEAM24_ALLOCATION_END_EPOCH']))
(p/'execution-context.json').write_text(json.dumps(ctx,indent=2)+'\n');(p/'profile-allocation-slurm.txt').write_text(info)
p=Path(sys.argv[2]);old=p/'execution-context.json';prev=json.loads(old.read_text());(p/f'unexecuted-context-{prev["allocation"]}.json').write_bytes(old.read_bytes())
(p/'executed-driver.sh').write_bytes((p/'run-study.sh').read_bytes())
old.write_text(json.dumps(dict(allocation=int(os.environ['SLURM_JOB_ID']),mode='salloc/srun interactive, direct experiment command',node=socket.gethostname(),gpus=4,cpu_threads=128,features='gpu&hbm40g',allocation_end_epoch=int(os.environ['TEAM24_ALLOCATION_END_EPOCH']),driver='executed-driver.sh',recorded_epoch=time.time()),indent=2)+'\n');(p/'allocation-slurm.txt').write_text(info)
for arg in sys.argv[1:]:
 p=Path(arg)
 with (p/f'gpu-state-allocation-{os.environ["SLURM_JOB_ID"]}.txt').open('w') as f:subprocess.run(['nvidia-smi','-q'],stdout=f,check=True)
PY
bash "$study29/profile-driver.sh" > "$study29/profile-$SLURM_JOB_ID.log" 2>&1
TEAM24_PORT_OFFSET=1000 bash "$study30/run-study.sh" > "$study30/slurm-$SLURM_JOB_ID.log" 2>&1
printf 'Both follow-up cohorts completed successfully\n'

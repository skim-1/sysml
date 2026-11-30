#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/acquire-on-ready-20261125-62
trap 'code=$?;if [ "$code" -ne 0 ] && [ ! -f "$run/exit-code.txt" ];then echo "$code" > "$run/exit-code.txt";fi' EXIT
source /pscratch/sd/r/rb895/team24-mpk/activate-multigpu.sh > /dev/null 2>&1
export TEAM24_ALLOCATION_END_EPOCH=$(date -d "$(scontrol show job "$SLURM_JOB_ID" -o | tr ' ' '\n' | sed -n 's/^EndTime=//p')" +%s)
export TEAM24_PORT_OFFSET=0
python - "$run" <<'PY'
import os,json,sys,socket,subprocess,time
from pathlib import Path
p=Path(sys.argv[1]);validation=json.loads((p/'preflight/validation.json').read_text())
assert len(validation)==3 and all(r['compile_passed'] for r in validation)
(p/'executed-driver.sh').write_bytes((p/'run-study.sh').read_bytes())
(p/'execution-context.json').write_text(json.dumps(dict(allocation=int(os.environ['SLURM_JOB_ID']),node=socket.gethostname(),gpus=4,cpu_threads=128,mode='salloc/srun interactive; direct experiment command',driver='executed-driver.sh',allocation_end_epoch=int(os.environ['TEAM24_ALLOCATION_END_EPOCH']),recorded_epoch=time.time()),indent=2)+'\n')
(p/'allocation-slurm.txt').write_text(subprocess.check_output(['scontrol','show','job',os.environ['SLURM_JOB_ID'],'-o'],text=True))
with (p/'allocation-gpu.txt').open('w') as f:subprocess.run(['nvidia-smi','-q'],stdout=f,check=True)
PY
pids=()
for gpu in 0 1 2 3;do
 timeout -k 5 180 "$run/check-publication" "$gpu" > "$run/publication-gpu$gpu.log" 2>&1 &
 pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
python - "$run" <<'PYPROOF'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);proof=[]
for gpu in range(4):
 lines=(p/f'publication-gpu{gpu}.log').read_text().splitlines()
 assert len(lines)==4 and all(line.startswith(f'PASS gpu{gpu} mode{mode} rounds1000 ') for mode,line in enumerate(lines)),lines
 proof.extend(lines)
(p/'publication-validation.json').write_text(json.dumps(dict(gpus=4,modes_per_gpu=4,rounds_per_mode=1000,total_publication_rounds=16000,payload_elements_checked=204800000,all_pass=True,records=proof),indent=2)+'\n')
PYPROOF
bash "$run/run-study.sh" > "$run/slurm-$SLURM_JOB_ID.log" 2>&1
printf 'Deferred local acquire GPU study completed successfully\n'

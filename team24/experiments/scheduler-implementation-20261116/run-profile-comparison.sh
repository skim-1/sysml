#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=50G
#SBATCH -t 00:25:00
#SBATCH -J team24-queue-traces
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/queue-policy-20261116-01/profile-slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/queue-policy-20261116-01"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export TEAM24_ASSIGNED_SM_PROFILER=1
export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
cd "$MPK_RUN"
trap 'code=$?; echo "PROFILE_EXIT_CODE=$code"; echo "$code" > "$MPK_RUN/profile-exit-code.txt"' EXIT
mkdir "$MPK_RUN/one-gpu-profiled"
for policy in fifo ready_priority; do
  out="$MPK_RUN/one-gpu-profiled/$policy"
  mkdir "$out"
  cd "$out"
  echo "START_PROFILE $policy $(date -Is)"
  srun -n 1 -c 32 --gpus-per-task=1 timeout 1200 python "$MIRAGE_HOME/demo/qwen3/demo.py" \
    --use-mirage --model Qwen/Qwen3-8B --prompt 'What is 2+2?' \
    --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 39 \
    --max-new-tokens 3 --benchmark-warmup 1 --benchmark-repeats 5 \
    --queue-policy "$policy" --save-tokens "$out/output.json" \
    --output-dir "$out/compiled" --assigned-sm-profiler \
    --assigned-save-all-trials --trace-name "$out/assigned" > "$out/run.log" 2>&1
  echo "DONE_PROFILE $policy $(date -Is)"
done
python - "$MPK_RUN" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1])
reference=json.loads((root/'one-gpu-smoke/fifo/output.json').read_text())['token_ids']
for policy in ['fifo','ready_priority']:
 d=json.loads((root/'one-gpu-profiled'/policy/'output.json').read_text())
 assert d['token_ids']==reference
 trials=[t for t in d['benchmark_trials'] if t['measured']]
 assert len(trials)==5
 assert all(t['token_ids_by_request']==[reference] for t in trials)
 for i in range(5):
  assert (root/'one-gpu-profiled'/policy/f'assigned.trial-{i:02d}.validation.json').exists()
print('PROFILE_TOKEN_AND_EXPORT_CHECKS_PASSED')
PY

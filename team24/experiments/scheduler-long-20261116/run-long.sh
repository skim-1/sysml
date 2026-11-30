#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=50G
#SBATCH -t 00:25:00
#SBATCH -J team24-long-policy
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/queue-long-20261116-01/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/queue-long-20261116-01"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
cd "$MPK_RUN"
trap 'code=$?; echo "EXIT_CODE=$code"; echo "$code" > "$MPK_RUN/exit-code.txt"' EXIT
date -Is
hostname
nvidia-smi -L
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")')
for mode in uninstrumented profiled; do
  for policy in fifo ready_priority; do
    out="$MPK_RUN/$mode/$policy"
    mkdir -p "$out"
    cd "$out"
    unset TEAM24_ASSIGNED_SM_PROFILER
    export NVCC_PREPEND_FLAGS=""
    flags=()
    if [ "$mode" = profiled ]; then
      export TEAM24_ASSIGNED_SM_PROFILER=1
      export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
      flags=(--assigned-sm-profiler --assigned-save-all-trials --trace-name "$out/assigned")
    fi
    echo "START $mode $policy $(date -Is)"
    srun -n 1 -c 32 --gpus-per-task=1 timeout 1200 python "$MIRAGE_HOME/demo/qwen3/demo.py" \
      --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt" \
      --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 118 \
      --max-new-tokens 3 --benchmark-warmup 1 --benchmark-repeats 5 \
      --queue-policy "$policy" --save-tokens "$out/output.json" \
      --output-dir "$out/compiled" "${flags[@]}" > "$out/run.log" 2>&1
    echo "DONE $mode $policy $(date -Is)"
  done
  python - "$MPK_RUN" "$mode" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]);mode=sys.argv[2]
ref=json.loads((root/'uninstrumented/fifo/output.json').read_text())
assert ref['prompt_length']==115
for policy in ['fifo','ready_priority']:
 d=json.loads((root/mode/policy/'output.json').read_text())
 assert d['prompt_length']==115
 assert d['token_ids']==ref['token_ids']
 trials=[t for t in d['benchmark_trials'] if t['measured']]
 assert len(trials)==5
 assert all(t['token_ids_by_request']==[ref['token_ids']] for t in trials)
 if mode=='profiled':
  assert all((root/mode/policy/f'assigned.trial-{i:02d}.validation.json').exists() for i in range(5))
print('LONG_PROMPT_TOKEN_CHECK_PASSED',mode)
PY
done
echo LONG_EXPERIMENT_COMPLETE

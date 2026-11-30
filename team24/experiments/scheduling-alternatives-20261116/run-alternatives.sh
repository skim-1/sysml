#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:30:00
#SBATCH -J team24-alt-sched
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/scheduling-alternatives-20261116-01/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/scheduling-alternatives-20261116-01"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export NVCC_PREPEND_FLAGS=""
unset TEAM24_ASSIGNED_SM_PROFILER
cd "$MPK_RUN"
trap 'code=$?; echo "$code" > "$MPK_RUN/exit-code.txt"; echo "EXPERIMENT_EXIT=$code"' EXIT
date -Is; hostname; nvidia-smi -L
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")')
visible_gpus=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
run_case() {
  name=$1;gpus=$2;policy=$3;workers=$4;schedulers=$5
  out="$MPK_RUN/$name"; mkdir "$out";cd "$out"
  echo "START $name $(date -Is)"
  command=(python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B
    --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 118
    --max-new-tokens 3 --benchmark-warmup 1 --benchmark-repeats 5
    --queue-policy "$policy" --worker-blocks "$workers" --scheduler-blocks "$schedulers"
    --save-tokens "$out/output.json" --output-dir "$out/compiled")
  set +e
  if [ "$gpus" = 1 ]; then
    CUDA_VISIBLE_DEVICES="${visible_gpus%%,*}" timeout 360 "${command[@]}" > run.log 2>&1
  else
    CUDA_VISIBLE_DEVICES="$visible_gpus" timeout 360 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none "${command[@]}" > run.log 2>&1
  fi
  code=$?
  set -e
  echo "$code" > exit-code.txt
  echo "DONE $name code=$code $(date -Is)"
  cd "$MPK_RUN"
  return "$code"
}
run_case 1g-fifo-w96-s12 1 fifo 96 12
bitmap_ok=0
if run_case 1g-bitmap-w96-s12 1 published_bitmap 96 12; then bitmap_ok=1; fi
run_case 4g-fifo-w96-s12 4 fifo 96 12
if [ "$bitmap_ok" = 1 ]; then
  run_case 4g-bitmap-w96-s12 4 published_bitmap 96 12 || true
fi
for sched in 8 4 2; do run_case "4g-fifo-w96-s$sched" 4 fifo 96 "$sched" || true; done
run_case 4g-fifo-w100-s8 4 fifo 100 8 || true
python "$MPK_RUN/summarize-alternatives.py" "$MPK_RUN"
echo ALTERNATIVES_COMPLETE

#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:30:00
#SBATCH -J team24-static-prio
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/static-priority-20261117-01/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/static-priority-20261117-01"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export MPK_PRIORITY_PROFILE="$MPK_RUN/training-profile.json"
export NVCC_PREPEND_FLAGS=""
unset TEAM24_ASSIGNED_SM_PROFILER
cd "$MPK_RUN"
trap 'code=$?; echo "$code" > "$MPK_RUN/exit-code.txt"; echo "EXPERIMENT_EXIT=$code"' EXIT
date -Is;hostname;nvidia-smi -L
python "$MIRAGE_HOME/tests/check_dispatch_order.py"
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")')
run_case() {
 name=$1;policy=$2;warmup=$3;repeats=$4;mode=$5
 out="$MPK_RUN/$name";mkdir -p "$out";cd "$out"
 echo "START $name $(date -Is)"
 command=(python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B
  --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 118
  --max-new-tokens 3 --benchmark-warmup "$warmup" --benchmark-repeats "$repeats"
  --queue-policy "$policy" --worker-blocks 96 --scheduler-blocks 12 --save-tokens "$out/output.json")
 if [ "$mode" = compile ];then
  command+=(--output-dir "$out/compiled")
 elif [ "$mode" = profile ];then
  command+=(--output-dir "$out/compiled" --assigned-sm-profiler --assigned-save-all-trials --trace-name "$out/assigned")
 else
  command+=(--load-compiled "$MPK_RUN/compile-$policy/compiled")
 fi
 set +e
 timeout 480 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none "${command[@]}" > run.log 2>&1
 code=$?;set -e
 echo "$code" > exit-code.txt;echo "DONE $name code=$code $(date -Is)";cd "$MPK_RUN"
 return "$code"
}
for policy in fifo static_control static_critical;do run_case "compile-$policy" "$policy" 2 5 compile;done
python "$MPK_RUN/summarize.py" "$MPK_RUN"
# Counterbalanced fresh-process repetitions, using immutable compiled kernels.
i=0
for policy in fifo static_control static_critical static_critical static_control fifo;do
 i=$((i+1));run_case "repeat-$i-$policy" "$policy" 3 10 reuse
done
python "$MPK_RUN/summarize.py" "$MPK_RUN"
export TEAM24_ASSIGNED_SM_PROFILER=1
export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
for policy in fifo static_control static_critical;do
 if [ -n "${SLURM_JOB_END_TIME:-}" ] && [ "$((SLURM_JOB_END_TIME - $(date +%s)))" -lt 480 ];then
  echo "PROFILE_DEFERRED_TIME_BUDGET $policy";continue
 fi
 run_case "profile-$policy" "$policy" 1 1 profile
done
python "$MPK_RUN/summarize.py" "$MPK_RUN"
echo STATIC_PRIORITY_EXPERIMENT_COMPLETE

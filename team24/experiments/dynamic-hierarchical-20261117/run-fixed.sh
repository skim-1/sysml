#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:30:00
#SBATCH -J team24-dyn-hier
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/dynamic-hierarchical-20261117-02/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/dynamic-hierarchical-20261117-02"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export NVCC_PREPEND_FLAGS=""
unset TEAM24_ASSIGNED_SM_PROFILER
cd "$MPK_RUN"
trap 'code=$?; echo "$code" > "$MPK_RUN/exit-code.txt"; echo "EXPERIMENT_EXIT=$code"' EXIT
date -Is;hostname;nvidia-smi -L
python "$MIRAGE_HOME/tests/check_runtime_alternatives.py" "$MPK_RUN/cpu-protocol-checks.json"
case_index=0
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")')
run_case() {
 name=$1;policy=$2;workers=$3;schedulers=$4;warmup=$5;repeats=$6;mode=$7
 out="$MPK_RUN/$name";mkdir -p "$out";cd "$out"
 echo "START $name $(date -Is)"
 case_index=$((case_index+1))
 export TEAM24_MASTER_PORT=$((20000 + (SLURM_JOB_ID % 20000) + case_index))
 command=(python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B
  --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 118
  --max-new-tokens 3 --benchmark-warmup "$warmup" --benchmark-repeats "$repeats"
  --queue-policy fifo --runtime-policy "$policy" --lending-blocks 4
  --worker-blocks "$workers" --scheduler-blocks "$schedulers" --save-tokens "$out/output.json")
 if [ "$mode" = compile ];then command+=(--output-dir "$out/compiled");limit=360
 elif [ "$mode" = profile ];then
  command+=(--output-dir "$out/compiled" --assigned-sm-profiler --assigned-save-all-trials --trace-name "$out/assigned");limit=360
 else command+=(--load-compiled "$MPK_RUN/compile-$policy-w$workers-s$schedulers/compiled");limit=150
 fi
 set +e
 timeout -k 15 "$limit" mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none "${command[@]}" > run.log 2>&1
 code=$?;set -e
 python "$MPK_RUN/cleanup-ranks.py" "$MIRAGE_HOME/demo/qwen3/demo.py"
 echo "$code" > exit-code.txt;echo "DONE $name code=$code $(date -Is)";cd "$MPK_RUN"
 return "$code"
}
run_case compile-fifo-w96-s12 fifo 96 12 1 3 compile
for spec in 'dynamic 96 12' 'hierarchical 96 12' 'dynamic 100 12' 'coordinator_fifo 96 12' 'coordinator_fifo 96 8' 'coordinator_fifo 100 8';do
 read -r policy workers schedulers <<< "$spec"
 run_case "compile-$policy-w$workers-s$schedulers" "$policy" "$workers" "$schedulers" 1 3 compile || true
done
python "$MPK_RUN/summarize.py" "$MPK_RUN"
# Reuse only kernels whose initial outputs and protocol counters passed.
i=0
for order in forward reverse;do
 while read -r policy workers schedulers;do
  i=$((i+1))
  if [ -n "${SLURM_JOB_END_TIME:-}" ] && [ "$((SLURM_JOB_END_TIME - $(date +%s)))" -lt 420 ];then
   echo "REPEAT_DEFERRED $policy w$workers s$schedulers";continue
  fi
  run_case "repeat-$i-$policy-w$workers-s$schedulers" "$policy" "$workers" "$schedulers" 3 10 reuse || true
 done < <(python "$MPK_RUN/summarize.py" "$MPK_RUN" --list "$order")
done
python "$MPK_RUN/summarize.py" "$MPK_RUN"
export TEAM24_ASSIGNED_SM_PROFILER=1
export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
for spec in 'fifo 96 12' 'dynamic 100 12' 'hierarchical 96 12';do
 read -r policy workers schedulers <<< "$spec"
 if [ -n "${SLURM_JOB_END_TIME:-}" ] && [ "$((SLURM_JOB_END_TIME - $(date +%s)))" -lt 420 ];then echo "PROFILE_DEFERRED $policy";continue;fi
 if [ ! -f "$MPK_RUN/compile-$policy-w$workers-s$schedulers/output.json" ];then continue;fi
 run_case "profile-$policy-w$workers-s$schedulers" "$policy" "$workers" "$schedulers" 1 1 profile || true
done
python "$MPK_RUN/summarize.py" "$MPK_RUN"
echo DYNAMIC_HIERARCHICAL_EXPERIMENT_COMPLETE

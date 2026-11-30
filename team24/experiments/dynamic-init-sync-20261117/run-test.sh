#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:15:00
#SBATCH -J team24-dyn-init
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/dynamic-init-sync-20261117-04/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/dynamic-init-sync-20261117-04"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export NVCC_PREPEND_FLAGS=""
unset TEAM24_ASSIGNED_SM_PROFILER
cd "$MPK_RUN";trap 'code=$?;echo "$code" > "$MPK_RUN/exit-code.txt"' EXIT
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")');i=0
for spec in 'dynamic_sync 96 compile' 'dynamic_sync 100 compile' 'dynamic_sync 96 reuse' 'dynamic_sync 100 reuse' 'dynamic 96 old' 'dynamic 100 old';do
 read -r policy workers mode <<< "$spec";i=$((i+1));name="$i-$policy-w$workers";out="$MPK_RUN/$name";mkdir "$out";cd "$out"
 export TEAM24_MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000 + i))
 command=(python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt"
 --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 118 --max-new-tokens 3
 --benchmark-warmup 0 --benchmark-repeats 20 --queue-policy fifo --runtime-policy "$policy"
 --worker-blocks "$workers" --scheduler-blocks 12 --lending-blocks 4 --diagnose-output --save-tokens "$out/output.json")
 if [ "$mode" = compile ];then command+=(--output-dir "$out/compiled")
 elif [ "$mode" = reuse ];then
  if [ "$workers" = 96 ];then compiled="$MPK_RUN/1-dynamic_sync-w96/compiled";else compiled="$MPK_RUN/2-dynamic_sync-w100/compiled";fi
  command+=(--load-compiled "$compiled")
 else command+=(--load-compiled "$PSCRATCH/team24-mpk/runs/dynamic-hierarchical-20261117-02/compile-dynamic-w$workers-s12/compiled");fi
 echo "START $name $(date -Is)"
 set +e;timeout -k 10 300 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none "${command[@]}" > run.log 2>&1;code=$?;set -e
 python "$MPK_RUN/cleanup-ranks.py" "$MIRAGE_HOME/demo/qwen3/demo.py"
 echo "$code" > exit-code.txt;echo "DONE $name code=$code $(date -Is)";cd "$MPK_RUN"
done
python "$MPK_RUN/summarize-diagnostics.py" "$MPK_RUN" --reference 151667,198,32313

#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:15:00
#SBATCH -J team24-local-ready
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/dynamic-local-ready-20261117-12/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/dynamic-local-ready-20261117-12"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export NVCC_PREPEND_FLAGS="";unset TEAM24_ASSIGNED_SM_PROFILER
cd "$MPK_RUN";trap 'code=$?;echo "$code" > "$MPK_RUN/exit-code.txt"' EXIT
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")');i=0
for spec in 'fifo 100 8 0 1 compile' 'dynamic_state 100 12 0 1 compile' 'dynamic_state 100 12 1 1 compile' 'dynamic_state 100 12 1 1 reuse' 'dynamic_state 100 12 1 2 compile';do
 read -r policy workers sched guard buffers mode <<< "$spec";i=$((i+1));name="$i-$policy-w$workers-b$buffers-g$guard"
 if [ "$i" = 1 ];then name="1-fifo-w100-b1";fi
 out="$MPK_RUN/$name";mkdir "$out";cd "$out"
 export TEAM24_MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000 + i)) TEAM24_LOCAL_READY="$guard"
 command=(python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt"
 --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 118 --max-new-tokens 3
 --benchmark-warmup 0 --benchmark-repeats 6 --queue-policy fifo --runtime-policy "$policy"
 --worker-blocks "$workers" --scheduler-blocks "$sched" --lending-blocks 4 --communication-buffers "$buffers"
 --diagnose-output --snapshot-dir "$out/snapshots" --save-tokens "$out/output.json")
 if [ "$mode" = compile ];then command+=(--output-dir "$out/compiled")
 else
  compiled="$MPK_RUN/3-dynamic_state-w100-b1-g1/compiled";ln -s "$compiled" "$out/compiled";command+=(--load-compiled "$compiled")
 fi
 echo "START $name local_ready=$TEAM24_LOCAL_READY $(date -Is)"
 set +e;timeout -k 10 300 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none "${command[@]}" > run.log 2>&1;code=$?;set -e
 python "$MPK_RUN/cleanup-ranks.py" "$MIRAGE_HOME/demo/qwen3/demo.py"
 echo "$code" > exit-code.txt;echo "DONE $name code=$code $(date -Is)";cd "$MPK_RUN"
done
python "$MPK_RUN/analyze-ledger.py" "$MPK_RUN"
python "$MPK_RUN/analyze-stages-fast.py" "$MPK_RUN"

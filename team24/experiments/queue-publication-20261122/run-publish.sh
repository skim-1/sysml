#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:30:00
#SBATCH -J team24-queue-pub
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/queue-publication-20261122-15/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/queue-publication-20261122-15"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export NVCC_PREPEND_FLAGS="" MPK_LOCAL_REDUCE_READY=1
unset TEAM24_ASSIGNED_SM_PROFILER TEAM24_LOCAL_READY
cd "$MPK_RUN";trap 'code=$?;echo "$code" > "$MPK_RUN/exit-code.txt"' EXIT
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")');i=0
for spec in 'fifo 0 reuse' 'coordinator_fifo 0 compile' 'fifo 1 compile' 'fifo 4 compile' 'fifo 16 compile' 'fifo 0 reuse';do
 read -r policy batch mode <<< "$spec";i=$((i+1));sched=8;loans=4;name="$i-$policy-p$batch";out="$MPK_RUN/$name";mkdir "$out";cd "$out"
 export TEAM24_MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000 + i)) MPK_QUEUE_PUBLISH_BATCH="$batch"
 command=(python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt"
 --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 118 --max-new-tokens 3
 --benchmark-warmup 2 --benchmark-repeats 12 --queue-policy fifo --runtime-policy "$policy"
 --worker-blocks 100 --scheduler-blocks "$sched" --lending-blocks "$loans" --communication-buffers 1
 --snapshot-dir "$out/snapshots" --save-tokens "$out/output.json")
 if [ "$mode" = compile ];then command+=(--output-dir "$out/compiled")
 else
  compiled="$PSCRATCH/team24-mpk/runs/local-ready-integration-20261122-13/1-fifo-w100-b1/compiled"
  ln -s "$compiled" "$out/compiled";command+=(--load-compiled "$compiled")
 fi
 echo "START $name $(date -Is)"
 set +e;timeout -k 10 300 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none "${command[@]}" > run.log 2>&1;code=$?;set -e
 python "$MPK_RUN/cleanup-ranks.py" "$MIRAGE_HOME/demo/qwen3/demo.py"
 echo "$code" > exit-code.txt;echo "DONE $name code=$code $(date -Is)";cd "$MPK_RUN"
done
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"

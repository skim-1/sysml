#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:25:00
#SBATCH -J team24-alt-profile
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/scheduling-alternatives-20261116-01/complete-slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/scheduling-alternatives-20261116-01"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
root=$MPK_RUN
trap 'code=$?;echo "$code" > "$root/complete-exit-code.txt";echo "COMPLETE_EXIT=$code"' EXIT
cd "$root";date -Is;hostname;nvidia-smi -L
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")')
# Fixed-worker ABBA comparison; all four processes use this same allocation.
mkdir "$root/resource-count-repeats"
unset TEAM24_ASSIGNED_SM_PROFILER;export NVCC_PREPEND_FLAGS=""
i=0
for sched in 12 8 8 12; do
 i=$((i+1));out="$root/resource-count-repeats/$i-s$sched";mkdir "$out";cd "$out"
 echo "START_COUNT_REPEAT $i s$sched $(date -Is)"
 timeout 180 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none python "$MIRAGE_HOME/demo/qwen3/demo.py" \
 --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 \
 --max-seq-length 118 --max-new-tokens 3 --benchmark-warmup 3 --benchmark-repeats 10 --queue-policy fifo \
 --worker-blocks 96 --scheduler-blocks "$sched" --load-compiled "$root/4g-fifo-w96-s$sched/compiled" \
 --save-tokens "$out/output.json" > run.log 2>&1
 echo "DONE_COUNT_REPEAT $i s$sched $(date -Is)"
done
# Profiles are diagnostics. Uninstrumented repeated timings determine gains.
mkdir "$root/profiled-complete"
for spec in 'baseline 96 12 fifo' 'published-bitmap 96 12 published_bitmap' 'fewer-schedulers 96 8 fifo' 'static-redistribution 100 8 fifo'; do
 read -r name workers sched policy <<< "$spec"
 out="$root/profiled-complete/$name";mkdir "$out";cd "$out"
 export TEAM24_ASSIGNED_SM_PROFILER=1
 export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
 echo "START_COMPLETE_PROFILE $name $(date -Is)"
 timeout 360 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none python "$MIRAGE_HOME/demo/qwen3/demo.py" \
 --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 \
 --max-seq-length 118 --max-new-tokens 3 --benchmark-warmup 1 --benchmark-repeats 2 \
 --queue-policy "$policy" --worker-blocks "$workers" --scheduler-blocks "$sched" \
 --save-tokens "$out/output.json" --output-dir "$out/compiled" --assigned-sm-profiler \
 --assigned-save-all-trials --trace-name "$out/assigned" > run.log 2>&1
 echo "DONE_COMPLETE_PROFILE $name $(date -Is)"
done
echo COMPLETE_DIAGNOSTICS_FINISHED

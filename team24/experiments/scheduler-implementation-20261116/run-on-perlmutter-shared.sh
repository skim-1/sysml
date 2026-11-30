#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=50G
#SBATCH -t 00:30:00
#SBATCH -J team24-queue-policy
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/queue-policy-20261116-01/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/queue-policy-20261116-01"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
cd "$MPK_RUN"
trap 'code=$?; echo "EXIT_CODE=$code"; date -Is; echo "$code" > "$MPK_RUN/exit-code.txt"' EXIT
date -Is
hostname
nvidia-smi -L
nvcc --version
python -c 'import mirage; print("MIRAGE_MODULE", mirage.__file__)'
echo START_ONE_GPU_SMOKE
srun -n 1 -c 32 --gpus-per-task=1 bash "$MIRAGE_HOME/tests/run_queue_policy_smoke.sh" "$MPK_RUN/one-gpu-smoke"
echo ONE_GPU_SMOKE_COMPLETE

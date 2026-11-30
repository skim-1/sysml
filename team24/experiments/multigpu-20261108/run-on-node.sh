#!/bin/bash
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
cd "$MPK_RUN"
exec > >(tee -a progress.log) 2>&1
date -Is
hostname
nvidia-smi -L
nvidia-smi topo -m
nvcc --version
mpirun --version | head -n 2
python -c 'import mirage; from mpi4py import MPI; print(mirage.__file__); print(MPI.Get_library_version())'
for lib in "$NVSHMEM_LIB_PATH"/*.so.3; do
  name="${lib%.3}"; test -e "$name" || ln -s "$(basename "$lib")" "$name"
done
nvcc -ccbin mpic++ -std=c++17 -arch=sm_80 -rdc=true -I"$MPI_INC_PATH" -I"$NVSHMEM_INC_PATH" "$PSCRATCH/team24-mpk/nvshmem-smoke.cu" -L"$NVSHMEM_LIB_PATH" -L"$MPI_LIB_PATH" -lnvshmem_host -lnvshmem_device -lmpi -o nvshmem-smoke
timeout 120 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none ./nvshmem-smoke
echo COMMUNICATION_SMOKE_PASSED
mkdir -p short/smoke-baseline
cd short/smoke-baseline
unset TEAM24_ASSIGNED_SM_PROFILER
timeout 1200 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B --prompt 'What is 2+2?' --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 39 --max-new-tokens 3 --benchmark-warmup 0 --benchmark-repeats 1 --save-tokens "$PWD/output.json" --output-dir "$PWD/compiled" > run.log 2>&1
echo FOUR_GPU_MODEL_SMOKE_PASSED

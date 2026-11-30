#!/bin/bash
source "$PSCRATCH/team24-mpk/activate.sh"
module load openmpi/5.0.7
module load cudatoolkit/12.9
export MPK_RUN="$PSCRATCH/team24-mpk/runs/multigpu-20261108-01"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps${PYTHONPATH:+:$PYTHONPATH}"
export NVSHMEM_INC_PATH="$PSCRATCH/team24-mpk/multigpu-deps/nvidia/nvshmem/include"
export NVSHMEM_LIB_PATH="$PSCRATCH/team24-mpk/multigpu-deps/nvidia/nvshmem/lib"
export MPI_INC_PATH="$OPENMPI_ROOT/include" MPI_LIB_PATH="$OPENMPI_ROOT/lib"
export LD_LIBRARY_PATH="$NVSHMEM_LIB_PATH:$MPI_LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMPI_CXX=/usr/bin/g++
export NVCC_PREPEND_FLAGS=""
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export NVSHMEM_BOOTSTRAP=MPI NVSHMEM_DISABLE_CUDA_VMM=1
export NVSHMEM_REMOTE_TRANSPORT=none NVSHMEM_SYMMETRIC_SIZE=2G
export NCCL_IB_DISABLE=1

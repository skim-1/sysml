# Node-local software layout (2026-12-03). $PSCRATCH is very slow for
# small-file reads today, so the conda env, MPK checkout, NVSHMEM and the
# SM profiler live under /tmp/team24-sk2799 (a RAM disk). Jobs unpack the
# tarball made by pack-tmp.sh to this same path, so conda's absolute paths
# stay valid. Model weights and run outputs stay on $PSCRATCH (large files
# read at normal speed).
T=/tmp/team24-sk2799
module load cudatoolkit/12.9 >/dev/null 2>&1
export PATH="$T/env/bin:$PATH"
export CONDA_PREFIX="$T/env"
export MPK_PROJECT_ROOT="$T"
export PYTHONNOUSERSITE=1
export HF_HOME="$PSCRATCH/huggingface"
export PIP_CACHE_DIR="$T/pipcache"
export CARGO_HOME="$T/cargo"
export MIRAGE_HOME="$T/sysml"
export MIRAGE_ROOT="$MIRAGE_HOME"
export CUDAToolkit_ROOT="$CUDA_HOME"
export OPENMPI_ROOT="$T/env"
export OPAL_PREFIX="$T/env"
export MPI_INC_PATH="$OPENMPI_ROOT/include"
export MPI_LIB_PATH="$OPENMPI_ROOT/lib"
export MPICC="$T/env/bin/mpicc"
export OMPI_CXX=/usr/bin/g++
export CUDAHOSTCXX=/usr/bin/g++
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
export PYTHONPATH="$MIRAGE_HOME/python:$T/multigpu-deps${PYTHONPATH:+:$PYTHONPATH}"
export NVSHMEM_INC_PATH="$T/multigpu-deps/nvidia/nvshmem/include"
export NVSHMEM_LIB_PATH="$T/multigpu-deps/nvidia/nvshmem/lib"
export LD_LIBRARY_PATH="$NVSHMEM_LIB_PATH:$MPI_LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NVSHMEM_BOOTSTRAP=MPI
export NVSHMEM_DISABLE_CUDA_VMM=1
export NVSHMEM_REMOTE_TRANSPORT=none
export NVSHMEM_SYMMETRIC_SIZE=2G
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=/usr/bin/gcc  # avoid the Cray cc wrapper adding libcudart

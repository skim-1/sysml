# Source AFTER $PSCRATCH/team24-mpk/activate.sh and after stage_local.py.
# Points Python, OpenMPI, NVSHMEM and MPK at the node-local copy in $T24_LOCAL.
: "${T24_LOCAL:=/tmp/t24}"
_old_env="$PSCRATCH/team24-mpk/env"
_new_env="$T24_LOCAL/env"
export CONDA_PREFIX="$_new_env"
export PATH="$_new_env/bin:${PATH//$_old_env\/bin:/}"
export OPAL_PREFIX="$_new_env"          # relocated OpenMPI finds its components
export OPENMPI_ROOT="$_new_env"
export MPI_INC_PATH="$_new_env/include" MPI_LIB_PATH="$_new_env/lib"
export MPICC="$_new_env/bin/mpicc"
export MIRAGE_HOME="$T24_LOCAL/sysml" MIRAGE_ROOT="$T24_LOCAL/sysml"
export NVSHMEM_INC_PATH="$T24_LOCAL/multigpu-deps/nvidia/nvshmem/include"
export NVSHMEM_LIB_PATH="$T24_LOCAL/multigpu-deps/nvidia/nvshmem/lib"
export PYTHONPATH="$MIRAGE_HOME/python:$T24_LOCAL/multigpu-deps"
export LD_LIBRARY_PATH="$NVSHMEM_LIB_PATH:$MPI_LIB_PATH:${LD_LIBRARY_PATH}"
unset _old_env _new_env

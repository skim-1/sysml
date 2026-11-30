module load conda cudatoolkit/12.4
export MPK_ROOT="$PSCRATCH/team24-mpk"
conda activate "$MPK_ROOT/env"
export PYTHONNOUSERSITE=1 HF_HOME="$PSCRATCH/huggingface" MIRAGE_HOME="$MPK_ROOT/mirage"
export CUDAHOSTCXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++"

export NVCC_PREPEND_FLAGS="-ccbin $CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++"

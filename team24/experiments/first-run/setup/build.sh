#!/bin/bash
#SBATCH -J team24-mpk
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q interactive
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
set -eo pipefail
p="$PSCRATCH/team24-mpk"
exec >>"$p/runs/build.log" 2>&1
echo "GPU setup started: $(hostname) job $SLURM_JOB_ID"
module load conda cudatoolkit/12.4
conda activate "$p/env"
export PYTHONNOUSERSITE=1 HF_HOME="$PSCRATCH/huggingface" MIRAGE_HOME="$p/mirage" CARGO_HOME="$p/cargo" PIP_CACHE_DIR="$p/pip-cache"
export CUDAHOSTCXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++"
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
export CUDAToolkit_ROOT=$CUDA_HOME
cd "$MIRAGE_HOME"
nvidia-smi -L
nvcc --version
python -m pip install 'cmake>=3.24,<4' cython z3-solver==4.16.0.0 graphviz 'setuptools<82' wheel 'cuda-python>=12.6,<13'
python -m pip install hatchling
python -m pip install --no-build-isolation -e . -v
{
python -c 'import torch, mirage as mi; x=torch.ones(1,device="cuda"); print(torch.cuda.get_device_name(0),x.item()); print("Workers, schedulers:",mi.get_configurations_from_gpu(0))'
HF_HUB_OFFLINE=1 python demo/qwen3/demo.py --help >/dev/null
echo "Verified Mirage import, CUDA compute and Qwen demo imports."
} | tee "$p/runs/verify.log"

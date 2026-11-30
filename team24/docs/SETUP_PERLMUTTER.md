# Perlmutter setup

This guide explains the setup used in the project and gives commands adapted
for this repository. The historical source scripts are linked at the end.
The adapted recipe has not been rerun on a fresh GPU node during publication.
Use your own NERSC username and authorized allocation account.

## 1 Know which terminal you are using

**Terminal 1 is your Mac.** Use it for SSH, Git and downloading result files.
**Terminal 2 is your Perlmutter shell.** Use it for environment setup and Slurm.
GPU compilation and execution belong on an allocated compute node. SSH alone
does not give you a GPU.

```bash
# Terminal 1 — Mac. Complete password/MFA in your own terminal.
ssh YOUR_NERSC_USERNAME@perlmutter.nersc.gov
```

Do not put passwords or access tokens in scripts, reports or Git. Reconnect
when SSH expires; saved files and submitted Slurm jobs have their own lifetime.

## 2 Clone this exact project branch

The original project root was `/pscratch/sd/r/rb895/team24-mpk`. `$PSCRATCH`
lets another team member use their own scratch directory. The example below
uses a new checkout and environment so it does not replace the old experiment.

```bash
# Terminal 2 — Perlmutter login node. Adapted checkout commands.
export MPK_PROJECT_ROOT="$PSCRATCH/team24-mpk"
mkdir -p "$MPK_PROJECT_ROOT"
git clone --branch team24/mpk-scheduler-study --recurse-submodules \
  https://github.com/skim-1/sysml.git "$MPK_PROJECT_ROOT/sysml"
export MPK_REPO_DIR="$MPK_PROJECT_ROOT/sysml"
cd "$MPK_REPO_DIR"
git rev-parse HEAD
git submodule status
```

If that destination already exists, inspect it and use a different new
directory instead of cloning over it. The root runtime is the saved
confirmation source, not every experimental prototype combined.

## 3 Get a GPU allocation

Replace `YOUR_ALLOCATION` with an account you may use. The historical scripts
used `m4999_g`; access is specific to the user/account. This is an adapted
four-GPU interactive example, following the
[NERSC interactive-job instructions](https://docs.nersc.gov/jobs/interactive/).

```bash
# Terminal 2 — request one node with all four GPUs.
salloc --account YOUR_ALLOCATION --constraint gpu --nodes 1 \
  --gpus 4 --qos interactive --time 00:30:00

# Terminal 2 — after allocation: enter its compute node with GPUs visible.
srun --nodes 1 --ntasks 1 --cpus-per-task 32 --gpus 4 --pty bash -l

# Terminal 2 — now on the compute node.
hostname
nvidia-smi -L
nvidia-smi topo -m
```

One-GPU shared allocations use different QOS/settings; consult the same NERSC
page. Do not launch a four-rank test in a one-GPU allocation. The project
compared one and four A100s on one NVLink node, not four separate nodes.

## 4 Understand the two software setups

| Component | Initial one-GPU work | Later four-GPU work |
| --- | --- | --- |
| Python | 3.11 | Existing project Python environment |
| PyTorch | 2.6.0 CUDA 12.4 wheel | Project environment retained; check its installed version |
| CUDA toolkit used for compilation | 12.4 | 12.9 |
| Host C++ compiler | Explicit conda GCC 13 | System GCC 13.2 through MPI wrapper |
| MPI | Not needed for one rank | OpenMPI 5.0.7 and mpi4py |
| NVSHMEM | Not needed for one rank | NVIDIA CUDA-12 package 3.5.21 |

The toolkit used by `nvcc` and the CUDA libraries bundled with PyTorch are
different version fields. Record both. The site's old NVSHMEM 3.2.5 module
was below the runtime's required 3.5.19. We used an isolated 3.5.21 package.
The [NVIDIA package release](https://pypi.org/project/nvidia-nvshmem-cu12/3.5.21/)
and [NVIDIA installation guide](https://docs.nvidia.com/nvshmem/release-notes-install-guide/install-guide/nvshmem-install-proc.html)
provide its source/version context.

Do not call a comparison against the earlier CUDA-12.4 run a controlled
one-versus-four-GPU scaling test. We ran a matching one-GPU control using the
later stack. Likewise, preserve GPU memory size, clocks, code, graph and
workload when comparing policies.

## 5 Prepare Python and build Mirage

The following is an adapted initial-environment recipe. The complete
[historical package snapshot](historical-single-gpu-packages.txt) records what
was installed then; it is an environment record, not a portable lock file.
It includes an editable Mirage reference that points to the original upstream
checkout. Do not install that reference over this branch.

```bash
# Terminal 2 — compute node. Create a NEW environment.
module load conda cudatoolkit/12.4
conda create -y -p "$PSCRATCH/team24-mpk/env-reproduce" -c conda-forge \
  python=3.11 pip 'gxx_linux-64=13' rust
conda activate "$PSCRATCH/team24-mpk/env-reproduce"
export PYTHONNOUSERSITE=1
export HF_HOME="$PSCRATCH/huggingface"
export MIRAGE_HOME="$PSCRATCH/team24-mpk/sysml"
export MIRAGE_ROOT="$MIRAGE_HOME"
export CUDAHOSTCXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++"
export CUDAToolkit_ROOT="$CUDA_HOME"

# Terminal 2 — historical Torch version and recorded build dependencies.
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'cmake>=3.24,<4' cython z3-solver==4.16.0.0 \
  graphviz 'setuptools<82' wheel 'cuda-python>=12.6,<13' hatchling
cd "$MIRAGE_HOME"
python -m pip install --no-build-isolation -e . -v

# Terminal 2 — verify the checkout imported and the GPU works.
python -c 'import torch,mirage; print(mirage.__file__); print(torch.__version__,torch.version.cuda); print(torch.ones(1,device="cuda"))'
```

The original build script additionally selected `CARGO_HOME` and `PIP_CACHE_DIR`
on scratch. The Cython dtype guard in `core.pyx` handles the optional
`torch.float8_e8m0fnu` attribute absent in the installed Torch version.
If runtime compilation picks an unsupported host compiler, fix its selection
using the recorded activation script rather than changing model math.

## 6 Activate the later MPI and NVSHMEM setup

For the four-GPU study we loaded CUDA 12.9 and OpenMPI 5.0.7 and installed
NVSHMEM in a separate target directory. The commands below adapt that layout
to a fresh checkout. They assume the environment from the previous section
is active. Module availability is a site setting; preserve the recorded
versions for a reproduction rather than silently substituting newer ones.

```bash
# Terminal 2 — compute node, Python environment active.
module load openmpi/5.0.7
module load cudatoolkit/12.9
export MPK_PROJECT_ROOT="$PSCRATCH/team24-mpk"
export MIRAGE_HOME="$MPK_PROJECT_ROOT/sysml"
export MIRAGE_ROOT="$MIRAGE_HOME"
export CUDAToolkit_ROOT="$CUDA_HOME"
export MPI_INC_PATH="$OPENMPI_ROOT/include"
export MPI_LIB_PATH="$OPENMPI_ROOT/lib"
export MPICC="$(command -v mpicc)"
export OMPI_CXX=/usr/bin/g++
export CUDAHOSTCXX=/usr/bin/g++
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS

# Terminal 2 — adapted dependency-install commands, not a GPU benchmark.
python -m pip install --no-deps --target "$MPK_PROJECT_ROOT/multigpu-deps" \
  nvidia-nvshmem-cu12==3.5.21
python -m pip install --no-binary=mpi4py mpi4py
export PYTHONPATH="$MIRAGE_HOME/python:$MPK_PROJECT_ROOT/multigpu-deps${PYTHONPATH:+:$PYTHONPATH}"
export NVSHMEM_INC_PATH="$MPK_PROJECT_ROOT/multigpu-deps/nvidia/nvshmem/include"
export NVSHMEM_LIB_PATH="$MPK_PROJECT_ROOT/multigpu-deps/nvidia/nvshmem/lib"
export LD_LIBRARY_PATH="$NVSHMEM_LIB_PATH:$MPI_LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NVSHMEM_BOOTSTRAP=MPI
export NVSHMEM_DISABLE_CUDA_VMM=1
export NVSHMEM_REMOTE_TRANSPORT=none
export NVSHMEM_SYMMETRIC_SIZE=2G
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

# Terminal 2 — verify the actual selected tools/libraries.
nvcc --version
mpirun --version
/usr/bin/g++ --version
python -c 'import mirage; from mpi4py import MPI; print(mirage.__file__); print(MPI.Get_library_version())'
```

The disabled remote transport is specific to one NVLink node. It is not a
multi-node setup. The original smoke script also created unversioned NVSHMEM
library symlinks where the wheel only supplied `.so.3` names; inspect
[`run-on-node.sh`](../experiments/multigpu-20261108/run-on-node.sh) before
compiling the smoke test. Do not reuse already compiled kernels from another
policy, resource count, profiling mode or incompatible configuration.

## 7 Cache the model weights

We used `Qwen/Qwen3-8B`, a dense model, with weights cached under `HF_HOME`.
An initial online download is required if those weights are absent. The
[Hugging Face download guide](https://huggingface.co/docs/huggingface_hub/guides/download)
documents the cache API. One adapted command, before enabling offline mode, is:

```bash
# Terminal 2 — network-enabled setup session, not part of measured latency.
export HF_HOME="$PSCRATCH/huggingface"
unset HF_HUB_OFFLINE
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B")'

# Terminal 2 — after the required model files are cached.
export HF_HUB_OFFLINE=1
```

Weights, loading and CUDA compilation are outside the timed invocation.
The [model repository](https://huggingface.co/Qwen/Qwen3-8B) identifies the model;
the original study did not freeze a separate model revision in this guide.
Use the same cached weights for every arm of a comparison.

## 8 Install the assigned SM profiler

This is the assigned tool, not MPK's older built-in recorder. Its own source
remained unchanged. The commit and A100 architecture target matter.

```bash
# Terminal 2 — setup on an allocated A100 node.
git clone https://github.com/leepoly/sm-profiler.git "$PSCRATCH/team24-mpk/sm-profiler"
export ASSIGNED="$PSCRATCH/team24-mpk/sm-profiler"
git -C "$ASSIGNED" checkout 71fb1c1629ded75ada34422951f264aa2f3a0832
git -C "$ASSIGNED" diff --exit-code
make -C "$ASSIGNED/cuda" ARCH=sm_80
python -m pip install --no-deps --no-build-isolation -e "$ASSIGNED/python"

# Terminal 2 — run the library's own demo separately from model timing.
(cd "$ASSIGNED/cuda" && ./sm_profiler_demo)
```

The recorded [`run-assigned.sh`](../experiments/assigned-sm-study/run-assigned.sh)
shows the exact integration flags: `TEAM24_ASSIGNED_SM_PROFILER=1`, the CUDA
include path and `--assigned-sm-profiler`. Worker and scheduler buffers are
separate. Nsight and Perfetto have distinct roles, explained in the analysis
guide. The supplied bare-performance helper deliberately disables profiling;
use a separate invocation for instrumentation.

## 9 Smoke-test before collecting a matrix

First run the five CPU checks in [the run guide](RUN_AND_ANALYZE.md). Then
verify CUDA, MPI and the four-GPU NVSHMEM ring. The original ring source is
[`nvshmem-smoke.cu`](../experiments/multigpu-20261108/nvshmem-smoke.cu).
Its build and four-rank command are in the adjacent `run-on-node.sh`.

That historical script also launches the model and assumes the original
scratch layout. Read or adapt its commands; do not blindly execute it against
an unrelated run directory. It records a successful ring test before the
first multi-GPU model baseline. Only after these checks should a fresh
reference/candidate pair be run with the published helper.

## 10 Save the environment and copy evidence back

Record each study in its own new directory. These are adapted capture commands:

```bash
# Terminal 2 — inside a NEW run directory.
python -m pip freeze > environment.txt
module list 2> modules.txt
nvidia-smi -q > gpu-environment.txt
nvcc --version > nvcc-version.txt
git -C "$MIRAGE_HOME" rev-parse HEAD > source-commit.txt
git -C "$MIRAGE_HOME" diff > source.patch
```

```bash
# Terminal 1 — Mac. Replace both placeholders with your actual locations.
scp -r YOUR_NERSC_USERNAME@perlmutter.nersc.gov:/absolute/run/directory ./downloaded-run
```

Check filenames, file sizes and hashes after transfer. The original confusion
between a kernel-summary CSV and a task-range CSV is why the analysis guide
explicitly lists their different schemas. Use `exit` to leave the compute
shell and allocation when finished. Jobs need a fresh allocation if their
time limit expires; SSH reconnection is a separate matter.

## 11 Original setup sources

| Source | What it preserves |
| --- | --- |
| [activate.sh](../experiments/first-run/setup/activate.sh) | Initial conda/CUDA/compiler activation. |
| [build.sh](../experiments/first-run/setup/build.sh) | Actual initial build commands and Slurm settings. |
| [activate-multigpu.sh](../experiments/multigpu-20261108/activate-multigpu.sh) | Actual later MPI/NVSHMEM environment. Its `MPK_RUN` points to the old study. |
| [run-on-node.sh](../experiments/multigpu-20261108/run-on-node.sh) | Communication compilation/smoke and first four-GPU model test. |
| [run-assigned.sh](../experiments/assigned-sm-study/run-assigned.sh) | Assigned-profiler build, commit check and separate instrumented invocation. |
| [run-confirmation.sh](../experiments/zero-split-confirmation-20261123/run-confirmation.sh) | Actual six-pair confirmation ordering and cached-library paths. |

These files preserve historical commands. The narrative guide adds a clearer
sequence and portable placeholders; it does not claim every adapted command
was the exact command entered in the original session.

#!/bin/bash
#SBATCH -J t24-paired40
#SBATCH -A m4999
#SBATCH -C gpu&hbm40g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
#SBATCH -t 04:00:00
#SBATCH -o /pscratch/sd/s/sk2799/team24-mpk/sched-alt/paired-job-%j.log
# Follows team24/docs/SETUP_PERLMUTTER.md and RUN_AND_ANALYZE.md:
# activate -> record environment -> verify tools -> NVSHMEM ring smoke ->
# documented FIFO reference helper -> smoke of new arms -> benchmark matrix.
# Deviations from the docs (2026-12-03): OpenMPI 5.0.8 from conda-forge
# (NERSC removed openmpi/5.0.7), and the software tree is unpacked to node
# /tmp because $PSCRATCH small-file reads are very slow today.
set -o pipefail
E=$HOME/sysml/team24/experiments/scheduler-alternatives-20261203
W=$PSCRATCH/team24-mpk/sched-alt; R=$W/smoke-$SLURM_JOB_ID; mkdir -p $R
echo "== unpack $(date +%T) on $(hostname)"
tar -C /tmp -xf $PSCRATCH/team24-mpk/team24-sk2799-tmp.tar || { echo UNPACK_FAILED; exit 1; }
source /tmp/team24-sk2799/activate.sh
echo "== unpacked $(date +%T)"

# Setup guide section 10: record the environment for this study.
python -m pip freeze > $R/environment.txt
module list 2> $R/modules.txt
nvidia-smi -q > $R/gpu-environment.txt
nvcc --version > $R/nvcc-version.txt
git -C $HOME/sysml rev-parse HEAD > $R/source-commit.txt
git -C $HOME/sysml diff > $R/source.patch

# Setup guide section 6/9: verify the selected tools and libraries.
hostname; nvidia-smi -L; nvidia-smi topo -m | head -6
nvcc --version | tail -1; mpirun --version | head -1; /usr/bin/g++ --version | head -1
python -c 'import torch, mirage; from mpi4py import MPI; print(mirage.__file__, torch.__version__, torch.version.cuda); print(MPI.Get_library_version().split(",")[0])' || { echo IMPORT_FAILED; exit 1; }

# Setup guide section 9: four-GPU NVSHMEM ring before any model run.
echo "== nvshmem ring $(date +%T)"
( cd $R && nvcc -ccbin mpic++ -std=c++17 -arch=sm_80 -rdc=true -I"$MPI_INC_PATH" -I"$NVSHMEM_INC_PATH" \
    /tmp/team24-sk2799/nvshmem-smoke.cu -L"$NVSHMEM_LIB_PATH" -L"$MPI_LIB_PATH" \
    -lnvshmem_host -lnvshmem_device -lmpi -o nvshmem-smoke \
  && timeout 120 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none ./nvshmem-smoke ) \
  || { echo NVSHMEM_SMOKE_FAILED; exit 1; }

# Run guide section 3: the documented FIFO reference helper (10 warmups, 30 runs).
echo "== documented reference helper $(date +%T)"
bash $MIRAGE_HOME/team24/scripts/run-confirmed-fifo.sh reference $R/doc-reference || echo "FAILED doc-reference"
echo "$R/doc-reference" > /dev/null
python $E/summarize.py $R/doc-reference 2>/dev/null || tail -30 $R/doc-reference/run.log

# Short smoke of the new scheduler arms before the matrix.
export WARM=1 REP=3 RUN_TIMEOUT=1200
ok=1
for spec in "steal 4" "steal_group 4" "hierarchical_steal 4" "steal 1"; do
  set -- $spec
  echo "== smoke $1 x$2 $(date +%T)"
  $E/run-arm.sh $1 $2 $R/$1-g$2 || { echo "FAILED $1 x$2"; ok=0; }
  s=$(python $E/summarize.py $R/$1-g$2); echo "$s"
  grep -q "151667, 198, 32313" <<< "$s" || { echo "TOKENS_BAD $1 x$2"; tail -40 $R/$1-g$2/run.log; ok=0; }
done
[[ $ok == 1 ]] || { echo SMOKE_FAILED; exit 1; }
echo SMOKE_OK
unset WARM REP RUN_TIMEOUT
bash $E/bench-paired.sh

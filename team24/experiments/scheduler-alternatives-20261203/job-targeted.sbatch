#!/bin/bash
#SBATCH -J t24-steal-tgt
#SBATCH -A m4999
#SBATCH -C gpu&hbm40g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
#SBATCH -t 01:45:00
#SBATCH -o /pscratch/sd/s/sk2799/team24-mpk/sched-alt/targeted-job-%j.log
# Targeted, low-overhead work stealing (MPK_STEAL_TARGETED) vs FIFO and vs
# the original flat stealer, plus two ablations:
#   steal_targeted       SiLU-only, wait threshold, backoff, 1 steal per wait
#   steal_targeted_all   same mechanisms, every whitelisted type stealable
#   steal_targeted_none  mask 0: nothing stealable = fixed overhead vs FIFO
# Same workload/resources/timing as Ravnoor's confirmation; 40 GB A100 node.
set -o pipefail
E=$HOME/sysml/team24/experiments/scheduler-alternatives-20261203
R=$PSCRATCH/team24-mpk/sched-alt/targeted-$SLURM_JOB_ID; mkdir -p $R
echo "== unpack $(date +%T) on $(hostname)"
tar -C /tmp -xf $PSCRATCH/team24-mpk/team24-sk2799-tmp.tar || { echo UNPACK_FAILED; exit 1; }
source /tmp/team24-sk2799/activate.sh
nvidia-smi -L
python -m pip freeze > $R/environment.txt; nvcc --version > $R/nvcc-version.txt
git -C $HOME/sysml rev-parse HEAD > $R/source-commit.txt
git -C $HOME/sysml diff > $R/source.patch
run() { echo "== $2 $(date +%T)"; $E/run-arm.sh $1 $3 $R/$2 || echo "FAILED $2"; python $E/summarize.py $R/$2; }

ok=1
for a in steal_targeted steal_targeted_all steal_targeted_none; do
  WARM=1 REP=3 RUN_TIMEOUT=1200 run $a smoke-$a 4
  python $E/summarize.py $R/smoke-$a | grep -q "151667, 198, 32313" || { echo "TOKENS_BAD $a"; tail -40 $R/smoke-$a/run.log; ok=0; }
done
[[ $ok == 1 ]] || { echo SMOKE_FAILED; exit 1; }
echo SMOKE_OK

export WARM=10 REP=30
orders=("fifo steal steal_targeted steal_targeted_all steal_targeted_none"
        "steal_targeted_none steal_targeted_all steal_targeted steal fifo"
        "steal_targeted fifo steal_targeted_none steal steal_targeted_all")
for p in 1 2 3; do
  for a in ${orders[$((p-1))]}; do run $a p$p-$a-g4 4; done
done
for p in 1 2; do
  if (( p == 1 )); then run fifo p$p-fifo-g1 1; run steal_targeted p$p-steal_targeted-g1 1
  else run steal_targeted p$p-steal_targeted-g1 1; run fifo p$p-fifo-g1 1; fi
done
python $E/summarize.py --csv $R/p* > $R/timing.csv
echo TARGETED_DONE

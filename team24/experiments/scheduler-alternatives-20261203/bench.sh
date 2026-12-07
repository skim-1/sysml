#!/bin/bash -l
# Poster benchmark: every requested scheduler alternative on one node, one
# build. Bare timing runs are interleaved in rounds (A, B, C, ... repeated);
# profiled runs come afterwards and are used only for timelines/attribution.
# Launch from a login node:
#   salloc -N 1 -q interactive -t 03:00:00 -C gpu --gpus 4 -c 128 -A m4999 \
#     srun -n 1 -c 128 --gpus 4 bench.sh
set -o pipefail
source /tmp/team24-sk2799/activate.sh  # node-local software, see activate-tmp.sh
E=$HOME/sysml/team24/experiments/scheduler-alternatives-20261203
R=$PSCRATCH/team24-mpk/sched-alt/bench-$SLURM_JOB_ID; mkdir -p $R
echo "results: $R  node: $(hostname)"; nvidia-smi -L
ROUNDS=${ROUNDS:-3}
ARMS4=${ARMS4:-"fifo zero_split bitmap lending steal steal_group hierarchical hierarchical_steal"}
ARMS1=${ARMS1:-"fifo bitmap steal steal_group"}
run() { # arm ngpu name
  echo "== $3 $(date +%T)"
  $E/run-arm.sh $1 $2 $R/$3 || echo "FAILED $3"
  python $E/summarize.py $R/$3
}
export WARM=${WARM:-10} REP=${REP:-30}
for r in $(seq 1 $ROUNDS); do
  for a in $ARMS4; do run $a 4 r$r-$a-g4; done
  for a in $ARMS1; do run $a 1 r$r-$a-g1; done
done
if [[ ${PROFILE_RUNS:-1} == 1 ]]; then
  export WARM=2 REP=3 PROFILE=1
  for a in $ARMS4; do run $a 4 prof-$a-g4; done
  for a in $ARMS1; do run $a 1 prof-$a-g1; done
fi
python $E/summarize.py --csv $R/r*-g* > $R/timing.csv
echo BENCH_DONE

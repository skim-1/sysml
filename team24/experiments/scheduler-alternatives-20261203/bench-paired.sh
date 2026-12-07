#!/bin/bash
# Paired comparison in the style of Ravnoor's zero-split confirmation
# (team24/experiments/zero-split-confirmation-20261123/run-confirmation.sh):
# each candidate is compared with a fresh FIFO reference process, in
# counterbalanced order (ref,cand / cand,ref / ...), 10 warmups + 30 measured
# invocations per process, same model/prompt/resources/flags.
# The zero_split pair reproduces his supported result as a calibration check.
set -o pipefail
source /tmp/team24-sk2799/activate.sh  # node-local software, see activate-tmp.sh
E=$HOME/sysml/team24/experiments/scheduler-alternatives-20261203
R=$PSCRATCH/team24-mpk/sched-alt/paired-$SLURM_JOB_ID; mkdir -p $R
echo "results: $R  node: $(hostname)"; nvidia-smi -L
PAIRS=${PAIRS:-3}
CANDS=${CANDS:-"zero_split steal steal_group hierarchical hierarchical_steal"}
export WARM=10 REP=30
run() { echo "== $2 $(date +%T)"; $E/run-arm.sh $1 4 $R/$2 || echo "FAILED $2"; python $E/summarize.py $R/$2; }
for c in $CANDS; do
  for p in $(seq 1 $PAIRS); do
    if (( p % 2 == 1 )); then run fifo $c-p$p-ref; run $c $c-p$p-cand
    else run $c $c-p$p-cand; run fifo $c-p$p-ref; fi
  done
done
python $E/summarize.py --csv $R/*-p* > $R/timing.csv
echo PAIRED_DONE

#!/bin/bash
# Verify the install (rebuild only if needed), smoke-test the new arms, then run the full benchmark.
set -o pipefail
source $PSCRATCH/team24-mpk/activate.sh
E=$HOME/sysml/team24/experiments/scheduler-alternatives-20261203
W=$PSCRATCH/team24-mpk/sched-alt; R=$W/smoke-$SLURM_JOB_ID-$(date +%H%M); mkdir -p $R
nvidia-smi -L
python $E/prewarm.py
if ! python -c 'import mirage, mirage.mpk.persistent_kernel' >/dev/null 2>&1; then
  echo "== rebuild $(date +%T)"
  ( cd $MIRAGE_HOME && MAX_JOBS=32 python -m pip install --no-build-isolation -e . > $R/build.log 2>&1 ) || { echo BUILD_FAILED; exit 1; }
fi
echo "== import ok $(date +%T)"
export WARM=1 REP=3 RUN_TIMEOUT=900
ok=1
for spec in "fifo 4" "steal 4" "steal_group 4" "hierarchical_steal 4" "steal 1"; do
  set -- $spec
  echo "== smoke $1 x$2 $(date +%T)"
  $E/run-arm.sh $1 $2 $R/$1-g$2 || { echo "FAILED $1 x$2"; ok=0; }
  python $E/summarize.py $R/$1-g$2
  grep -q "151667, 198, 32313" <(python $E/summarize.py $R/$1-g$2) || { echo "TOKENS_BAD $1 x$2"; tail -40 $R/$1-g$2/run.log; ok=0; }
done
[[ $ok == 1 ]] || { echo SMOKE_FAILED; exit 1; }
echo SMOKE_OK
unset WARM REP RUN_TIMEOUT
exec $E/bench.sh

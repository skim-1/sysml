#!/usr/bin/env bash
# One benchmark process for one scheduler arm.
# usage: run-arm.sh ARM NGPU OUTDIR [extra demo args...]
#   ARM: fifo | zero_split | bitmap | lending | steal | steal_group |
#        hierarchical | hierarchical_steal | steal_targeted |
#        steal_targeted_all | steal_targeted_none
# Env: WARM (default 10), REP (default 30), PROFILE=1 for an assigned
#      SM-profiler run (separate, instrumented; never used for latency).
set -euo pipefail
arm=$1; ngpu=$2; out=$3; shift 3
[[ -e $out ]] && { echo "exists: $out" >&2; exit 2; }
repo=$MIRAGE_HOME
mkdir -p "$out"

# Baseline settings shared by every arm (same as the Nov 23 confirmation).
export MPK_LOCAL_REDUCE_READY=1 MPK_QUEUE_PUBLISH_BATCH=0
export MPK_STABLE_ROOT_ASSIGNMENT=0 MPK_SKIP_READY_SLEEP=0
export MPK_FAST_EMPTY_SIGNALS=0 MPK_GPU_LOCAL_POLL=0
export MPK_UNIFIED_LENDING=0 MPK_LEND_CHUNK_ROWS=0
export MPK_IDENTITY_CONTROL=none TEAM24_SM_SCHEDULER_ONLY=0 HF_HUB_OFFLINE=1
export TEAM24_MASTER_PORT=$((20000 + RANDOM % 20000))
unset TEAM24_ASSIGNED_SM_PROFILER NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS

queue=fifo; runtime=fifo; lend=0
case $arm in
  fifo) ;;
  zero_split) runtime=dynamic_state; export MPK_IDENTITY_CONTROL=zero_split ;;
  bitmap) queue=published_bitmap ;;
  lending) runtime=dynamic_state; lend=4; export MPK_UNIFIED_LENDING=1 ;;
  steal) runtime=steal ;;
  steal_group) runtime=steal_group ;;
  hierarchical) runtime=hierarchical; lend=1 ;;
  hierarchical_steal) runtime=hierarchical_steal; lend=1 ;;
  # Low-overhead targeted stealing (MPK_STEAL_TARGETED) and its ablations.
  steal_targeted) runtime=steal_targeted ;;                                  # SiLU only
  steal_targeted_all) runtime=steal_targeted; export MPK_STEAL_TYPE_MASK=0x1fffff ;;  # all whitelisted types
  steal_targeted_none) runtime=steal_targeted; export MPK_STEAL_TYPE_MASK=0 ;;        # nothing stealable: fixed overhead
  *) echo "unknown arm $arm" >&2; exit 2 ;;
esac

prof=()
if [[ ${PROFILE:-0} == 1 ]]; then
  export TEAM24_ASSIGNED_SM_PROFILER=1
  export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$MPK_PROJECT_ROOT/sm-profiler/cuda"
  export PYTHONPATH="$MPK_PROJECT_ROOT/sm-profiler/python:$repo/demo/qwen3:$PYTHONPATH"
  prof=(--assigned-sm-profiler --trace-name "$out/trace")
fi

prompt=$(python -c 'print("Explain how a GPU executes tasks. " * 12, end="")')
cd -- "$out"
echo "arm=$arm ngpu=$ngpu queue=$queue runtime=$runtime lend=$lend host=$(hostname)" > "$out/arm.txt"
WARM=${WARM:-10}; REP=${REP:-30}
# Always launch through mpirun (also for one GPU): a bare python under srun
# makes mpi4py try to reach Slurm's PMIx server and hang.
launch=(mpirun --stdin none --mca ras '^slurm' --host localhost:$ngpu -np $ngpu --bind-to none python)
timeout ${RUN_TIMEOUT:-1500} "${launch[@]}" "$repo/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B \
  --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 \
  --max-seq-length 118 --max-new-tokens 3 \
  --benchmark-warmup $WARM --benchmark-repeats $REP --queue-policy $queue \
  --runtime-policy $runtime --worker-blocks 100 --lm-head-partitions 100 \
  --scheduler-blocks 8 --lending-blocks $lend --communication-buffers 2 \
  "${prof[@]}" \
  --save-tokens "$out/output.json" --output-dir "$out/compiled" "$@" > "$out/run.log" 2>&1

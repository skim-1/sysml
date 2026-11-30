#!/usr/bin/env bash
# Run inside an existing four-GPU allocation and activated MPK environment.
set -euo pipefail
if [[ $# -ne 2 || ( $1 != reference && $1 != candidate ) || $2 != /* ]]; then
  echo 'Usage: run-confirmed-fifo.sh reference|candidate /absolute/new-output-directory' >&2
  exit 2
fi
kind=$1
out=$2
if [[ -e $out ]]; then
  echo 'Choose a new output directory to avoid mixing measurements.' >&2
  exit 2
fi
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p -- "$out"
export MIRAGE_HOME="$repo" MIRAGE_ROOT="$repo"
export PYTHONPATH="$repo/python${PYTHONPATH:+:$PYTHONPATH}"
export MPK_LOCAL_REDUCE_READY=1 MPK_QUEUE_PUBLISH_BATCH=0
export MPK_STABLE_ROOT_ASSIGNMENT=0 MPK_SKIP_READY_SLEEP=0
export MPK_FAST_EMPTY_SIGNALS=0 MPK_GPU_LOCAL_POLL=0
export MPK_UNIFIED_LENDING=0 MPK_LEND_CHUNK_ROWS=0 MPK_LENDING_BLOCKS=0
export TEAM24_SM_SCHEDULER_ONLY=0
unset TEAM24_ASSIGNED_SM_PROFILER NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
policy=fifo
export MPK_IDENTITY_CONTROL=none
if [[ $kind == candidate ]]; then
  policy=dynamic_state
  export MPK_IDENTITY_CONTROL=zero_split
fi
prompt=$(python -c 'print("Explain how a GPU executes tasks. " * 12, end="")')
cd -- "$out"
mpirun --stdin none --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none \
  python "$repo/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B \
  --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 \
  --max-seq-length 118 --max-new-tokens 3 \
  --benchmark-warmup 10 --benchmark-repeats 30 --queue-policy fifo \
  --runtime-policy "$policy" --worker-blocks 100 --lm-head-partitions 100 \
  --scheduler-blocks 8 --lending-blocks 0 --communication-buffers 2 \
  --snapshot-dir "$out/snapshots" --save-tokens "$out/output.json" \
  --output-dir "$out/compiled" > "$out/run.log" 2>&1

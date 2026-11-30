#!/bin/bash
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export CUDA_VISIBLE_DEVICES=0
outroot="$MPK_RUN/one-gpu-control"
mkdir "$outroot"
exec > >(tee -a "$MPK_RUN/progress.log") 2>&1
for case_name in short long; do
  if [ "$case_name" = short ]; then
    prompt='What is 2+2?'; seq=39
  else
    prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")'); seq=118
  fi
  for mode in baseline profiled; do
    out="$outroot/$case_name/$mode"; mkdir -p "$out"; cd "$out"
    unset TEAM24_ASSIGNED_SM_PROFILER
    export NVCC_PREPEND_FLAGS=""
    flags=()
    if [ "$mode" = profiled ]; then
      export TEAM24_ASSIGNED_SM_PROFILER=1
      export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
      flags=(--assigned-sm-profiler --assigned-save-all-trials --trace-name "$out/assigned")
    fi
    echo "START one-gpu-control $case_name $mode $(date -Is)"
    timeout 1200 python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length "$seq" --max-new-tokens 3 --benchmark-warmup 1 --benchmark-repeats 5 --save-tokens "$out/output.json" --output-dir "$out/compiled" "${flags[@]}" > run.log 2>&1
    echo "DONE one-gpu-control $case_name $mode $(date -Is)"
  done
done
echo ONE_GPU_CONTROL_COMPLETE

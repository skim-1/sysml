#!/bin/bash
set -euo pipefail
set -x
source "$PSCRATCH/team24-mpk/activate.sh"
cd "$1"
ASSIGNED="$PSCRATCH/team24-mpk/sm-profiler"
git -C "$ASSIGNED" rev-parse HEAD > assigned-profiler-commit.txt
git -C "$ASSIGNED" diff --exit-code > assigned-profiler.diff
# Build and run the assigned CUDA demo on A100, not its default sm_90a target.
make -C "$ASSIGNED/cuda" ARCH=sm_80 > profiler-build.log 2>&1
(cd "$ASSIGNED/cuda" && ./sm_profiler_demo) > profiler-demo.log 2>&1
python -m pip install --no-deps --no-build-isolation -e "$ASSIGNED/python" > profiler-install.log 2>&1
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
nvidia-smi -q > gpu-environment.txt
git -C "$MIRAGE_HOME" diff > mpk-integration.patch
args=(--use-mirage --model Qwen/Qwen3-8B --prompt 'What is 2+2?' --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 39 --benchmark-warmup 1 --benchmark-repeats 3)
# Same GPU baseline, with both profiler implementations disabled.
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" --save-tokens "$PWD/baseline.json" 2>&1 | tee baseline.log
# Only the assigned profiler's CUDA device API is compiled for this process.
export TEAM24_ASSIGNED_SM_PROFILER=1
export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DTEAM24_ASSIGNED_SM_PROFILER -I$ASSIGNED/cuda"
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" --assigned-sm-profiler --trace-name "$PWD/assigned" --save-tokens "$PWD/profiled.json" 2>&1 | tee profiled.log
python - <<'PY'
import json
from pathlib import Path
a,b=[json.loads(Path(n+'.json').read_text()) for n in ['baseline','profiled']]
assert a['token_ids']==b['token_ids']==[151667,198,32313]
for r in [a,b]:
 for t in r['benchmark_trials']:assert t['token_ids_by_request']==[[151667,198,32313]]
print('Baseline and assigned-profiler warmup/measured output IDs match.')
PY

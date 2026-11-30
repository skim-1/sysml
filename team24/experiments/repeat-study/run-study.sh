#!/bin/bash
set -euo pipefail
# Terminal 1 (Perlmutter GPU allocation): save every command and its output.
set -x
NSYS=$(command -v nsys)
source "$PSCRATCH/team24-mpk/activate.sh"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$1"
nvidia-smi -q > gpu-environment.txt
python -m pip freeze > environment.txt
"$NSYS" --version > nsight-version.txt
git -C "$MIRAGE_HOME" rev-parse HEAD > commit.txt
git -C "$MIRAGE_HOME" diff > source.patch
args=(--use-mirage --model Qwen/Qwen3-8B --prompt 'What is 2+2?' --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 39)
# First process: one warmup, five same-process CUDA-event latency measurements.
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" --benchmark-warmup 1 --benchmark-repeats 5 --save-tokens "$PWD/baseline.json" 2>&1 | tee baseline.log
# Second process: repeat identical work under Nsight after its own warmup.
MPK_NSYS_CAPTURE=1 "$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --output="$PWD/repeated-nsight" python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" --benchmark-warmup 1 --benchmark-repeats 5 --save-tokens "$PWD/nsight.json" 2>&1 | tee nsight.log
"$NSYS" stats --report cuda_gpu_kern_sum --format csv repeated-nsight.nsys-rep > nsight-kernel-summary.txt
"$NSYS" stats --report cuda_gpu_trace --format csv repeated-nsight.nsys-rep > nsight-gpu-trace.txt
"$NSYS" stats --report cuda_api_sum --format csv repeated-nsight.nsys-rep > nsight-api-summary.txt
# Third process: CSV records task identity, dependency wait/barrier, and compute.
# Export only the final measured run; zeroing prevents warmup records mixing in.
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" --benchmark-warmup 1 --benchmark-repeats 3 --profiling --trace-name "$PWD/tasks" --save-tokens "$PWD/instrumented.json" 2>&1 | tee instrumented.log
python - <<'PY'
import json
from pathlib import Path
results=[json.loads(Path(n+'.json').read_text()) for n in ['baseline','nsight','instrumented']]
expected=results[0]['token_ids']
assert expected==[151667,198,32313],expected
for result in results:
 assert result['token_ids']==expected
 for trial in result['benchmark_trials']:
  assert trial['token_ids_by_request']==[expected],trial
print('All warmup/measured outputs agree across baseline, Nsight, and CSV instrumentation.')
PY

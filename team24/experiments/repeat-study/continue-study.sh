#!/bin/bash
set -euo pipefail
set -x
source "$PSCRATCH/team24-mpk/activate.sh"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$1"
args=(--use-mirage --model Qwen/Qwen3-8B --prompt 'What is 2+2?' --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 39)
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" --benchmark-warmup 1 --benchmark-repeats 3 --profiling --trace-name "$PWD/tasks" --save-tokens "$PWD/instrumented.json" 2>&1 | tee instrumented.log
# Independent execution path: token comparison only; its timing boundaries differ.
python "$MIRAGE_HOME/demo/qwen3/demo.py" --model Qwen/Qwen3-8B --prompt 'What is 2+2?' --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 39 --save-tokens "$PWD/torch-reference.json" 2>&1 | tee torch-reference.log
python - <<'PY'
import json
from pathlib import Path
expected=[151667,198,32313]
for mode in ['baseline','nsight','instrumented','torch-reference']:
 r=json.loads(Path(mode+'.json').read_text());assert r['token_ids']==expected,(mode,r['token_ids'])
 for t in r.get('benchmark_trials',[]):assert t['token_ids_by_request']==[expected],(mode,t)
print('All recorded outputs agree, including PyTorch path. Three-token test only.')
PY

#!/bin/bash
set -euo pipefail
set -x
source "$PSCRATCH/team24-mpk/activate.sh"
cd "$1"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
ASSIGNED="$PSCRATCH/team24-mpk/sm-profiler"
BASE_NVCC_FLAGS="$NVCC_PREPEND_FLAGS"
git -C "$ASSIGNED" rev-parse HEAD > assigned-profiler-commit.txt
git -C "$ASSIGNED" diff --exit-code > assigned-profiler.diff
git -C "$MIRAGE_HOME" diff > mpk-integration.patch
nvidia-smi -q > gpu-environment.txt
python - <<'PY'
from transformers import AutoTokenizer
from pathlib import Path
import json
T=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',local_files_only=True)
for name,prompt in [('short','What is 2+2?'),('long','Explain how a GPU executes tasks. '*12)]:
 messages=[{'role':'system','content':'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'},{'role':'user','content':prompt}]
 text=T.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
 n=len(T(text)['input_ids']);p=Path(name);p.mkdir(exist_ok=True)
 (p/'case.json').write_text(json.dumps({'case':name,'prompt':prompt,'chat_prompt_tokens':n,'max_seq_length':n+3,'generated_tokens_requested':3,'batch_size':1,'gpus':1,'model':'Qwen/Qwen3-8B'},indent=2)+'\n')
 print(name,n,n+3)
PY
for case_name in short long; do
 cd "$1/$case_name"
 prompt=$(python -c 'import json;print(json.load(open("case.json"))["prompt"],end="")')
 seq=$(python -c 'import json;print(json.load(open("case.json"))["max_seq_length"])')
 unset TEAM24_ASSIGNED_SM_PROFILER || true
 export NVCC_PREPEND_FLAGS="$BASE_NVCC_FLAGS"
 args=(--use-mirage --model Qwen/Qwen3-8B --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length "$seq" --max-new-tokens 3 --benchmark-warmup 1 --benchmark-repeats 5)
 python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" --save-tokens "$PWD/baseline.json" 2>&1 | tee baseline.log
 cp task_graph_0.json baseline-task-graph.json
 export TEAM24_ASSIGNED_SM_PROFILER=1
 export NVCC_PREPEND_FLAGS="$BASE_NVCC_FLAGS -DTEAM24_ASSIGNED_SM_PROFILER -I$ASSIGNED/cuda"
 python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" --assigned-sm-profiler --assigned-save-all-trials --trace-name "$PWD/assigned" --save-tokens "$PWD/profiled.json" 2>&1 | tee profiled.log
 python - <<'PY'
import json
from pathlib import Path
a,b=[json.loads(Path(n+'.json').read_text())for n in ['baseline','profiled']]
assert a['token_ids']==b['token_ids']
for r in [a,b]:
 assert len([t for t in r['benchmark_trials']if t['measured']])==5
 for t in r['benchmark_trials']:assert t['token_ids_by_request']==[a['token_ids']]
assert json.loads(Path('baseline-task-graph.json').read_text())==json.loads(Path('task_graph_0.json').read_text())
print('VALIDATED: all trial output IDs and baseline/profiled task graphs match')
PY
 cd "$1"
done
git -C "$ASSIGNED" diff --exit-code

#!/bin/bash
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate.sh"
cd "$1"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
nvidia-smi -L
git -C "$MIRAGE_HOME" rev-parse HEAD
args=(--use-mirage --model Qwen/Qwen3-8B --prompt "What is 2+2?" --max-num-batched-requests 1 --max-num-pages 2)
# Bound this short inference using the same chat template as the demo.
limit=$(python - <<'PY'
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
messages = [{"role":"system","content":"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},{"role":"user","content":"What is 2+2?"}]
text = t.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(len(t(text).input_ids) + 3)
PY
)
args+=(--max-seq-length "$limit")
echo "Baseline | sequence limit $limit | one request"
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" --save-tokens "$PWD/baseline.json" 2>&1 | tee baseline.log
echo "Profile | identical prompt, weights, and sequence limit"
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" --profiling --trace-name "$PWD/profile" --save-tokens "$PWD/profiled.json" 2>&1 | tee profiled.log
python - <<'PY'
import json
a,b = [json.load(open(f))["token_ids"] for f in ("baseline.json","profiled.json")]
assert a and a == b, (a,b)
print("Matching generated IDs:", a)
PY

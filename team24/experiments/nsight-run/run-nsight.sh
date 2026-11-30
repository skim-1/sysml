#!/bin/bash
set -eo pipefail
NSYS=$(command -v nsys)
source "$PSCRATCH/team24-mpk/activate.sh"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 MPK_NSYS_CAPTURE=1
cd "$PSCRATCH/team24-mpk/runs/nsight-run"
"$NSYS" --version | tee nsight-version.txt
nvidia-smi -L | tee gpu.txt
git -C "$MIRAGE_HOME" rev-parse HEAD > commit.txt
git -C "$MIRAGE_HOME" diff > source.patch
# Capture CUDA activity only around inference, after model load and compilation.
"$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none   --capture-range=cudaProfilerApi --capture-range-end=stop   --output=mpk-qwen3-1gpu   python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage   --model Qwen/Qwen3-8B --prompt "What is 2+2?"   --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 39   --save-tokens "$PWD/nsight-output.json" 2>&1 | tee capture.log
"$NSYS" stats --report cuda_gpu_kern_sum --format csv mpk-qwen3-1gpu.nsys-rep > kernel-stats-output.txt
"$NSYS" stats --report cuda_gpu_trace --format csv mpk-qwen3-1gpu.nsys-rep > kernel-trace-output.txt
"$NSYS" stats --report cuda_api_sum --format csv mpk-qwen3-1gpu.nsys-rep > cuda-api-output.txt
python - <<'PY'
import json
from pathlib import Path
a=json.loads(Path("../first-run/baseline.json").read_text())["token_ids"]
b=json.loads(Path("nsight-output.json").read_text())["token_ids"]
assert a==b and a, (a,b)
print("Nsight run matches baseline token IDs", b)
PY

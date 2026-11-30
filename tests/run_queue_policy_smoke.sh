#!/usr/bin/env bash
# Run only inside an allocated Perlmutter GPU node with the MPK environment active.
set -euo pipefail
: "${MIRAGE_HOME:?Set MIRAGE_HOME to the checkout containing the new policy}"
if [ "$#" -ne 1 ]; then
  echo "Usage: bash tests/run_queue_policy_smoke.sh NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi
outroot=$(python -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$1")
# Refuse to overwrite prior results.
mkdir "$outroot"
unset TEAM24_ASSIGNED_SM_PROFILER
export NVCC_PREPEND_FLAGS=""
# Respect Slurm's assigned GPU IDs, including shared-node allocations.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
fi
for policy in fifo ready ready_priority; do
  out="$outroot/$policy"
  mkdir "$out"
  (
    cd "$out"
    # Each policy compiles into its own directory; no reuse of FIFO binaries.
    timeout 1200 python "$MIRAGE_HOME/demo/qwen3/demo.py" \
      --use-mirage --model Qwen/Qwen3-8B --prompt 'What is 2+2?' \
      --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 39 \
      --max-new-tokens 3 --benchmark-warmup 1 --benchmark-repeats 5 \
      --queue-policy "$policy" --save-tokens "$out/output.json" \
      --output-dir "$out/compiled" > "$out/run.log" 2>&1
  )
done
python - "$outroot" <<'PY'
import json, pathlib, statistics, sys
root = pathlib.Path(sys.argv[1])
reference = json.loads((root / 'fifo/output.json').read_text())['token_ids']
summary = {}
for policy in ['fifo', 'ready', 'ready_priority']:
    data = json.loads((root / policy / 'output.json').read_text())
    assert data['queue_policy'] == policy
    assert data['token_ids'] == reference, (policy, 'token mismatch')
    trials = [t for t in data['benchmark_trials'] if t['measured']]
    assert len(trials) == 5
    assert all(t['token_ids_by_request'] == [reference] for t in trials)
    values = [t['gpu_elapsed_ms'] for t in trials]
    summary[policy] = dict(trials_ms=values, mean_ms=statistics.mean(values),
                           min_ms=min(values), max_ms=max(values))
(root / 'smoke-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
print('PASS: short-prompt token agreement across all measured trials; '
      'this is not a full numerical correctness test.')
PY

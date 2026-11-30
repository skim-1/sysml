#!/bin/bash
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
cd "$MPK_RUN"
exec > >(tee -a progress.log) 2>&1
for case_name in short long; do
  if [ "$case_name" = short ]; then
    prompt='What is 2+2?'; seq=39
  else
    prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")'); seq=118
  fi
  for mode in baseline profiled; do
    out="$MPK_RUN/$case_name/$mode"
    if [ -s "$out/output.json" ]; then
      echo "PRESERVED completed $case_name $mode"
      continue
    fi
    mkdir -p "$out"
    cd "$out"
    flags=()
    unset TEAM24_ASSIGNED_SM_PROFILER
    export NVCC_PREPEND_FLAGS=""
    if [ "$mode" = profiled ]; then
      export TEAM24_ASSIGNED_SM_PROFILER=1
      export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
      flags=(--assigned-sm-profiler --assigned-save-all-trials --trace-name "$out/assigned")
    fi
    echo "START $case_name $mode $(date -Is)"
    timeout 1200 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length "$seq" --max-new-tokens 3 --benchmark-warmup 1 --benchmark-repeats 5 --save-tokens "$out/output.json" --output-dir "$out/compiled" "${flags[@]}" > run.log 2>&1
    echo "DONE $case_name $mode $(date -Is)"
    cd "$MPK_RUN"
  done
  python - "$case_name" <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1]);a=json.loads((p/'baseline/output.json').read_text());b=json.loads((p/'profiled/output.json').read_text())
assert a['token_ids']==b['token_ids'],(a['token_ids'],b['token_ids'])
for mode in ['baseline','profiled']:
 for rank in range(4):
  d=json.loads((p/mode/f'rank{rank}.trials.json').read_text());trials=[t for t in d['trials'] if t['measured']]
  assert len(trials)==5
  assert all(t['token_ids_by_request']==[a['token_ids']] for t in trials)
  if mode=='profiled':
   for trial in range(5):
    assert (p/mode/f'assigned.rank{rank}.trial-{trial:02d}.validation.json').exists()
print('VALIDATED: both modes, all four ranks, five trials and token IDs',sys.argv[1],flush=True)
PY
done
echo MATRIX_COMPLETE

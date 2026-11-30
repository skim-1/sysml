#!/bin/bash
# Called by the summary driver while the original allocation is still active.
set -eo pipefail
root=$MPK_RUN
if [ -f "$root/repeat-fixed.sh" ]; then bash "$root/repeat-fixed.sh"; fi
mkdir "$root/profiled"
while read -r name workers sched policy; do
  if [ -n "${SLURM_JOB_END_TIME:-}" ]; then
    remain=$((SLURM_JOB_END_TIME - $(date +%s)))
    if [ "$remain" -lt 300 ]; then echo "PROFILE_SKIPPED_TIME_BUDGET $name";continue;fi
  fi
  out="$root/profiled/$name";mkdir "$out";cd "$out"
  export TEAM24_ASSIGNED_SM_PROFILER=1
  export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
  prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")')
  echo "START_PROFILE $name $(date -Is)"
  set +e
  timeout 360 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none python "$MIRAGE_HOME/demo/qwen3/demo.py" \
    --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt" --max-num-batched-requests 1 \
    --max-num-pages 2 --max-seq-length 118 --max-new-tokens 3 --benchmark-warmup 1 --benchmark-repeats 2 \
    --queue-policy "$policy" --worker-blocks "$workers" --scheduler-blocks "$sched" \
    --save-tokens "$out/output.json" --output-dir "$out/compiled" --assigned-sm-profiler \
    --assigned-save-all-trials --trace-name "$out/assigned" > run.log 2>&1
  code=$?
  set -e
  echo "$code" > exit-code.txt
  echo "DONE_PROFILE $name code=$code $(date -Is)"
done < <(python - "$root" <<'PY'
import json,pathlib,sys
s=json.loads((pathlib.Path(sys.argv[1])/'alternatives-summary.json').read_text())
names=['4g-fifo-w96-s12']
if s.get('4g-bitmap-w96-s12',{}).get('exit_code')==0:names.append('4g-bitmap-w96-s12')
options=[(v['mean_ms'],k) for k,v in s.items() if k.startswith('4g-fifo-') and v.get('exit_code')==0]
best=min(options)[1]
if best not in names:names.append(best)
if '4g-fifo-w96-s8' not in names and s.get('4g-fifo-w96-s8',{}).get('exit_code')==0:names.append('4g-fifo-w96-s8')
for name in names:
 v=s[name];print(name,v['workers'],v['scheduler_blocks'],v['queue_policy'])
PY
)
python - "$root" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]);ref=json.loads((root/'4g-fifo-w96-s12/output.json').read_text())['token_ids'];out={}
for folder in sorted((root/'profiled').iterdir()):
 code=int((folder/'exit-code.txt').read_text());out[folder.name]={'exit_code':code}
 if code:continue
 for rank in range(4):
  d=json.loads((folder/f'rank{rank}.trials.json').read_text());trials=[t for t in d['trials'] if t['measured']]
  assert len(trials)==2 and all(t['token_ids_by_request']==[ref] for t in trials)
  for i in range(2):assert (folder/f'assigned.rank{rank}.trial-{i:02d}.validation.json').exists()
 out[folder.name]['all_rank_tokens_and_exports_checked']=True
(root/'profile-validation.json').write_text(json.dumps(out,indent=2)+'\n')
print('PROFILE_COMPARISONS_CHECKED')
PY

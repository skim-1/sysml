#!/bin/bash
set -eo pipefail
root=$MPK_RUN
best=$(python - "$root" <<'PY'
import json,pathlib,sys
s=json.loads((pathlib.Path(sys.argv[1])/'alternatives-summary.json').read_text())
options=[(v['mean_ms'],k) for k,v in s.items() if k.startswith('4g-fifo-') and k!='4g-fifo-w96-s12' and v.get('exit_code')==0]
print(min(options)[1])
PY
)
mkdir "$root/repeats"
unset TEAM24_ASSIGNED_SM_PROFILER
export NVCC_PREPEND_FLAGS=""
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")')
i=0
for name in 4g-fifo-w96-s12 "$best" "$best" 4g-fifo-w96-s12; do
  i=$((i+1));out="$root/repeats/$i-$name";mkdir "$out";cd "$out"
  read -r workers sched < <(python - "$root" "$name" <<'PY'
import json,pathlib,sys
v=json.loads((pathlib.Path(sys.argv[1])/'alternatives-summary.json').read_text())[sys.argv[2]]
print(v['workers'],v['scheduler_blocks'])
PY
)
  echo "START_REPEAT $i $name $(date -Is)"
  timeout 180 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none python "$MIRAGE_HOME/demo/qwen3/demo.py" \
    --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 \
    --max-seq-length 118 --max-new-tokens 3 --benchmark-warmup 3 --benchmark-repeats 10 \
    --queue-policy fifo --worker-blocks "$workers" --scheduler-blocks "$sched" \
    --load-compiled "$root/$name/compiled" --save-tokens "$out/output.json" > run.log 2>&1
  echo "DONE_REPEAT $i $name $(date -Is)"
done
python - "$root" <<'PY'
import json,pathlib,sys,statistics
root=pathlib.Path(sys.argv[1]);reference=json.loads((root/'4g-fifo-w96-s12/output.json').read_text())['token_ids'];s={}
for folder in sorted((root/'repeats').iterdir()):
 perrank=[]
 for rank in range(4):
  trials=[t for t in json.loads((folder/f'rank{rank}.trials.json').read_text())['trials'] if t['measured']]
  assert len(trials)==10 and all(t['token_ids_by_request']==[reference] for t in trials)
  perrank.append([t['gpu_elapsed_ms'] for t in trials])
 values=[max(x[i] for x in perrank) for i in range(10)]
 s[folder.name]={'trials_max_rank_ms':values,'mean_ms':statistics.mean(values),'min_ms':min(values),'max_ms':max(values),'all_tokens_match':True}
(root/'repeat-summary.json').write_text(json.dumps(s,indent=2)+'\n')
print('REPEAT_COMPARISON',json.dumps(s))
PY

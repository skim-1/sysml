#!/bin/bash
set -eo pipefail
root=$MPK_RUN; mkdir "$root/fixed-repeats"
unset TEAM24_ASSIGNED_SM_PROFILER;export NVCC_PREPEND_FLAGS=""
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")');i=0
for sched in 8 8 12; do
 i=$((i+1));name="4g-fifo-w96-s$sched";out="$root/fixed-repeats/$i-$name";mkdir "$out";cd "$out"
 echo "START_FIXED_REPEAT $i $name $(date -Is)"
 timeout 180 mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none python "$MIRAGE_HOME/demo/qwen3/demo.py" \
 --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt" --max-num-batched-requests 1 --max-num-pages 2 \
 --max-seq-length 118 --max-new-tokens 3 --benchmark-warmup 3 --benchmark-repeats 10 --queue-policy fifo \
 --worker-blocks 96 --scheduler-blocks "$sched" --load-compiled "$root/$name/compiled" --save-tokens "$out/output.json" > run.log 2>&1
 echo "DONE_FIXED_REPEAT $i $name $(date -Is)"
done
python - "$root" <<'PY'
import json,pathlib,sys,statistics
root=pathlib.Path(sys.argv[1]);folders=[root/'repeats/4-4g-fifo-w96-s12',*sorted((root/'fixed-repeats').iterdir())]
ref=json.loads((root/'4g-fifo-w96-s12/output.json').read_text())['token_ids'];s={}
for folder in folders:
 times=[]
 for rank in range(4):
  trials=[t for t in json.loads((folder/f'rank{rank}.trials.json').read_text())['trials'] if t['measured']]
  assert len(trials)==10 and all(t['token_ids_by_request']==[ref] for t in trials)
  times.append([t['gpu_elapsed_ms'] for t in trials])
 values=[max(x[i] for x in times) for i in range(10)]
 s[str(folder.relative_to(root))]={'mean_ms':statistics.mean(values),'trials_max_rank_ms':values,'all_tokens_match':True}
(root/'fixed-repeat-summary.json').write_text(json.dumps(s,indent=2)+'\n')
print('FIXED_WORKER_REPEATS_CHECKED',json.dumps(s))
PY

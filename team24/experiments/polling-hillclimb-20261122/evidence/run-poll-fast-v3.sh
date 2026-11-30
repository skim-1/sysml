#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:30:00
#SBATCH -J team24-poll-fast
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/polling-hillclimb-20261122-17/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/polling-hillclimb-20261122-17"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export MPK_LOCAL_REDUCE_READY=1
unset TEAM24_LOCAL_READY
cd "$MPK_RUN";trap 'code=$?;echo "$code" > "$MPK_RUN/exit-code.txt"' EXIT
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")');caseid=0
run_case() {
 name=$1;policy=$2;sched=$3;loans=$4;batch=$5;stable=$6;mode=$7;warm=$8;repeats=$9;cached=${10:-};sleep=${11:-0};signals=${12:-0}
 caseid=$((caseid+1));out="$MPK_RUN/$name";mkdir "$out";cd "$out"
 export TEAM24_MASTER_PORT=$((12000 + SLURM_JOB_ID % 10000 + caseid)) MPK_QUEUE_PUBLISH_BATCH="$batch" MPK_STABLE_ROOT_ASSIGNMENT="$stable" MPK_SKIP_READY_SLEEP="$sleep" MPK_FAST_EMPTY_SIGNALS="$signals"
 export NVCC_PREPEND_FLAGS="";unset TEAM24_ASSIGNED_SM_PROFILER
 if [ "$mode" = profile ];then
  export TEAM24_ASSIGNED_SM_PROFILER=1
  export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
 fi
 python - "$name" "$policy" "$sched" "$loans" "$batch" "$stable" "$mode" "$sleep" "$signals" <<'PY'
import sys,json,time
name,policy,sched,loans,batch,stable,mode,sleep,signals=sys.argv[1:]
json.dump(dict(name=name,policy=policy,schedulers=int(sched),loans=int(loans),batch=int(batch),stable=int(stable),mode=mode,skip_ready_sleep=int(sleep),fast_empty_signals=int(signals),start_epoch=time.time()),open('case-config.json','w'),indent=2)
PY
 nvidia-smi -q -d CLOCK,POWER,TEMPERATURE > gpu-state.txt 2>&1 || true
 command=(python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt"
 --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 118 --max-new-tokens 3
 --benchmark-warmup "$warm" --benchmark-repeats "$repeats" --queue-policy fifo --runtime-policy "$policy"
 --worker-blocks 100 --scheduler-blocks "$sched" --lending-blocks "$loans" --communication-buffers 2
 --snapshot-dir "$out/snapshots" --save-tokens "$out/output.json")
 if [ "$mode" = reuse ];then
  ln -s "$cached" "$out/compiled";command+=(--load-compiled "$cached")
 else command+=(--output-dir "$out/compiled");fi
 limit=300
 if [ "$mode" = profile ];then command+=(--assigned-sm-profiler --assigned-save-all-trials --trace-name "$out/assigned");limit=720;fi
 echo "START $name $(date -Is)"
 set +e;timeout -k 10 "$limit" mpirun --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none "${command[@]}" > run.log 2>&1;code=$?;set -e
 python "$MPK_RUN/cleanup-ranks.py" "$MIRAGE_HOME/demo/qwen3/demo.py"
 echo "$code" > exit-code.txt;echo "DONE $name code=$code $(date -Is)";cd "$MPK_RUN"
}
python "$MPK_RUN/choose-reference.py" "$PSCRATCH/team24-mpk/runs/scheduler-confirmation-20261122-16" "$MPK_RUN"
run_case original-fifo-start fifo 8 4 0 0 reuse 10 20 "$PSCRATCH/team24-mpk/runs/scheduler-confirmation-20261122-16/compile-baseline/compiled" 0 0
read -r policy sched loans batch stable reference < "$MPK_RUN/reference.tsv"
run_case compile-reference "$policy" "$sched" "$loans" "$batch" "$stable" reuse 10 20 "$reference" 0 0
run_case compile-sleep "$policy" "$sched" "$loans" "$batch" "$stable" compile 10 20 "" 1 0
run_case compile-signals "$policy" "$sched" "$loans" "$batch" "$stable" compile 10 20 "" 0 1
run_case compile-both "$policy" "$sched" "$loans" "$batch" "$stable" compile 10 20 "" 1 1
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
python "$MPK_RUN/select-fast.py" "$MPK_RUN"
read -r fsleep fsignals fast < "$MPK_RUN/fast.tsv"
i=0
for kind in reference fast fast reference reference fast fast reference;do
 i=$((i+1))
 if [ "$kind" = reference ];then cached="$reference";sleep=0;signals=0;else cached="$fast";sleep="$fsleep";signals="$fsignals";fi
 run_case "repeat-$i-$kind" "$policy" "$sched" "$loans" "$batch" "$stable" reuse 10 20 "$cached" "$sleep" "$signals"
done
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
run_case original-fifo-end fifo 8 4 0 0 reuse 10 20 "$PSCRATCH/team24-mpk/runs/scheduler-confirmation-20261122-16/compile-baseline/compiled" 0 0
read -r policy sched loans batch stable reference < "$MPK_RUN/reference.tsv"
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
for kind in reference fast;do
 if [ "$kind" = reference ];then sleep=0;signals=0;else sleep="$fsleep";signals="$fsignals";fi
 if [ -n "${SLURM_JOB_END_TIME:-}" ] && [ "$((SLURM_JOB_END_TIME - $(date +%s)))" -lt 480 ];then echo "PROFILE_DEFERRED $kind";continue;fi
 run_case "profile-$kind" "$policy" "$sched" "$loans" "$batch" "$stable" profile 0 1 "" "$sleep" "$signals"
done
python "$MPK_RUN/analyze-profile.py" "$MPK_RUN"
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"

#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:30:00
#SBATCH -J team24-chunks
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/chunked-lending-20261123-25/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/chunked-lending-20261123-25"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export MPK_LOCAL_REDUCE_READY=1
unset TEAM24_LOCAL_READY
cd "$MPK_RUN";trap 'code=$?;echo "$code" > "$MPK_RUN/exit-code.txt"' EXIT
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")');caseid=0
run_case() {
 name=$1;policy=$2;sched=$3;loans=$4;batch=$5;stable=$6;mode=$7;warm=$8;repeats=$9;cached=${10:-};sleep=${11:-0};signals=${12:-0};scope=${13:-0};workers=${14:-100};unified=${15:-0};chunks=${16:-0}
 caseid=$((caseid+1));out="$MPK_RUN/$name";mkdir "$out";cd "$out"
 export TEAM24_MASTER_PORT=$((12000 + SLURM_JOB_ID % 10000 + caseid)) MPK_QUEUE_PUBLISH_BATCH="$batch" MPK_STABLE_ROOT_ASSIGNMENT="$stable" MPK_SKIP_READY_SLEEP="$sleep" MPK_FAST_EMPTY_SIGNALS="$signals"
 export MPK_GPU_LOCAL_POLL="$scope" TEAM24_WORKERS="$workers" MPK_UNIFIED_LENDING="$unified" MPK_LEND_CHUNK_ROWS="$chunks"
 export NVCC_PREPEND_FLAGS="";unset TEAM24_ASSIGNED_SM_PROFILER
 if [ "$mode" = profile ];then
  export TEAM24_ASSIGNED_SM_PROFILER=1
  export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
 fi
 python - "$name" "$policy" "$sched" "$loans" "$batch" "$stable" "$mode" "$sleep" "$signals" <<'PY'
import sys,json,time,os
name,policy,sched,loans,batch,stable,mode,sleep,signals=sys.argv[1:]
json.dump(dict(name=name,policy=policy,schedulers=int(sched),loans=int(loans),batch=int(batch),stable=int(stable),mode=mode,skip_ready_sleep=int(sleep),fast_empty_signals=int(signals),gpu_local_poll=int(os.environ["MPK_GPU_LOCAL_POLL"]),workers=int(os.environ["TEAM24_WORKERS"]),lm_head_partitions=100,unified_lending=int(os.environ["MPK_UNIFIED_LENDING"]),lending_chunk_rows=int(os.environ["MPK_LEND_CHUNK_ROWS"]),start_epoch=time.time()),open('case-config.json','w'),indent=2)
PY
 nvidia-smi -q -d CLOCK,POWER,TEMPERATURE > gpu-state.txt 2>&1 || true
 command=(python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt"
 --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 118 --max-new-tokens 3
 --benchmark-warmup "$warm" --benchmark-repeats "$repeats" --queue-policy fifo --runtime-policy "$policy"
 --worker-blocks "$workers" --lm-head-partitions 100 --scheduler-blocks "$sched" --lending-blocks "$loans" --communication-buffers 2
 --snapshot-dir "$out/snapshots" --save-tokens "$out/output.json")
 if [ "$mode" = reuse ];then
  ln -s "$cached" "$out/compiled";command+=(--load-compiled "$cached")
 else command+=(--output-dir "$out/compiled");fi
 limit=300
 if [ "$mode" = profile ];then command+=(--assigned-sm-profiler --assigned-save-all-trials --trace-name "$out/assigned");limit=720;fi
 echo "START $name $(date -Is)"
 set +e;timeout -k 10 "$limit" mpirun --stdin none --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none "${command[@]}" > run.log 2>&1;code=$?;set -e
 python "$MPK_RUN/cleanup-ranks.py" "$MIRAGE_HOME/demo/qwen3/demo.py"
 echo "$code" > exit-code.txt;echo "DONE $name code=$code $(date -Is)";cd "$MPK_RUN"
}
reference="$PSCRATCH/team24-mpk/runs/scheduler-confirmation-20261122-16/compile-baseline/compiled"
whole="$PSCRATCH/team24-mpk/runs/dynamic-unified-20261123-24/compile-unified104/compiled"
run_case compile-reference fifo 8 4 0 0 reuse 10 30 "$reference" 0 0 0 100 0 0
run_case compile-whole dynamic_state 8 4 0 0 reuse 10 30 "$whole" 0 0 0 104 1 0
for rows in 4 16 64;do
 run_case "compile-chunk$rows" dynamic_state 8 4 0 0 compile 10 30 "" 0 0 0 104 1 "$rows"
done
python "$MPK_RUN/audit-resources.py" "$MPK_RUN"
python "$MPK_RUN/check-identical-graphs.py" "$MPK_RUN"
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/check-lending-stats.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
python "$MPK_RUN/select-chunks.py" "$MPK_RUN"
read -r rows fast < "$MPK_RUN/fast.tsv"
i=0
# Fixed balanced order, four fresh processes per arm. Screens excluded.
for kind in reference whole fast fast whole reference whole reference fast reference fast whole;do
 i=$((i+1));workers=104;policy=dynamic_state;unified=1;chunks=0
 case "$kind" in
 reference) cached="$reference";workers=100;policy=fifo;unified=0;;
 whole) cached="$whole";;
 fast) cached="$fast";chunks="$rows";;
 esac
 run_case "repeat-$i-$kind" "$policy" 8 4 0 0 reuse 10 30 "$cached" 0 0 0 "$workers" "$unified" "$chunks"
done
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/check-lending-stats.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
for kind in fast whole reference;do
 workers=104;policy=dynamic_state;unified=1;chunks=0
 case "$kind" in
 reference) workers=100;policy=fifo;unified=0;;
 fast) chunks="$rows";;
 esac
 if [ -n "${SLURM_JOB_END_TIME:-}" ] && [ "$((SLURM_JOB_END_TIME - $(date +%s)))" -lt 420 ];then echo "PROFILE_DEFERRED $kind";continue;fi
 run_case "profile-$kind" "$policy" 8 4 0 0 profile 0 1 "" 0 0 0 "$workers" "$unified" "$chunks"
done
python "$MPK_RUN/analyze-profile.py" "$MPK_RUN"
python "$MPK_RUN/check-identical-graphs.py" "$MPK_RUN"
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/check-lending-stats.py" "$MPK_RUN"
python "$MPK_RUN/check-completeness.py" "$MPK_RUN"

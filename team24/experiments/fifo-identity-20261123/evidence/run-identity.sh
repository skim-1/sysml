#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:30:00
#SBATCH -J team24-identity
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/fifo-identity-20261123-26/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/fifo-identity-20261123-26"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export MPK_LOCAL_REDUCE_READY=1
unset TEAM24_LOCAL_READY
cd "$MPK_RUN";trap 'code=$?;echo "$code" > "$MPK_RUN/exit-code.txt"' EXIT
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")');caseid=0
run_case() {
 name=$1;policy=$2;sched=$3;loans=$4;batch=$5;stable=$6;mode=$7;warm=$8;repeats=$9;cached=${10:-};sleep=${11:-0};signals=${12:-0};scope=${13:-0};workers=${14:-100};unified=${15:-0};chunks=${16:-0};identity=${17:-none}
 caseid=$((caseid+1));out="$MPK_RUN/$name";mkdir "$out";cd "$out"
 export TEAM24_MASTER_PORT=$((12000 + SLURM_JOB_ID % 10000 + caseid)) MPK_QUEUE_PUBLISH_BATCH="$batch" MPK_STABLE_ROOT_ASSIGNMENT="$stable" MPK_SKIP_READY_SLEEP="$sleep" MPK_FAST_EMPTY_SIGNALS="$signals"
 export MPK_GPU_LOCAL_POLL="$scope" TEAM24_WORKERS="$workers" MPK_UNIFIED_LENDING="$unified" MPK_LEND_CHUNK_ROWS="$chunks" MPK_IDENTITY_CONTROL="$identity"
 export NVCC_PREPEND_FLAGS="" TEAM24_SM_SCHEDULER_ONLY=0;unset TEAM24_ASSIGNED_SM_PROFILER
 if [ "$mode" = profile ] || [ "$mode" = osprofile ];then
  if [ "$mode" = osprofile ];then export TEAM24_SM_SCHEDULER_ONLY=1;fi
  export TEAM24_ASSIGNED_SM_PROFILER=1
  export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
 fi
 python - "$name" "$policy" "$sched" "$loans" "$batch" "$stable" "$mode" "$sleep" "$signals" <<'PY'
import sys,json,time,os
name,policy,sched,loans,batch,stable,mode,sleep,signals=sys.argv[1:]
json.dump(dict(name=name,policy=policy,schedulers=int(sched),loans=int(loans),batch=int(batch),stable=int(stable),mode=mode,skip_ready_sleep=int(sleep),fast_empty_signals=int(signals),gpu_local_poll=int(os.environ["MPK_GPU_LOCAL_POLL"]),workers=int(os.environ["TEAM24_WORKERS"]),lm_head_partitions=100,unified_lending=int(os.environ["MPK_UNIFIED_LENDING"]),lending_chunk_rows=int(os.environ["MPK_LEND_CHUNK_ROWS"]),identity_control=os.environ["MPK_IDENTITY_CONTROL"],assigned_profiler_scope=("scheduler" if mode=="osprofile" else "full" if mode=="profile" else "off"),start_epoch=time.time()),open('case-config.json','w'),indent=2)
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
 if [ "$mode" = profile ] || [ "$mode" = osprofile ];then command+=(--assigned-sm-profiler --assigned-save-all-trials --trace-name "$out/assigned");limit=720;fi
 echo "START $name $(date -Is)"
 set +e;timeout -k 10 "$limit" mpirun --stdin none --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none "${command[@]}" > run.log 2>&1;code=$?;set -e
 python "$MPK_RUN/cleanup-ranks.py" "$MIRAGE_HOME/demo/qwen3/demo.py"
 echo "$code" > exit-code.txt;echo "DONE $name code=$code $(date -Is)";cd "$MPK_RUN"
}
reference="$PSCRATCH/team24-mpk/runs/scheduler-confirmation-20261122-16/compile-baseline/compiled"
active="$PSCRATCH/team24-mpk/runs/chunked-lending-20261123-25/compile-chunk64/compiled"
run_case compile-reference fifo 8 0 0 0 reuse 10 30 "$reference" 0 0 0 100 0 0 none
run_case compile-sync fifo 8 0 0 0 compile 10 30 "" 0 0 0 100 0 0 sync
run_case compile-state fifo 8 0 0 0 compile 10 30 "" 0 0 0 100 0 0 state
run_case compile-split dynamic_state 8 0 0 0 compile 10 30 "" 0 0 0 100 0 0 zero_split
run_case compile-unified dynamic_state 8 0 0 0 compile 10 30 "" 0 0 0 100 1 0 zero_unified
run_case active-anchor dynamic_state 8 4 0 0 reuse 10 30 "$active" 0 0 0 104 1 64 none
python "$MPK_RUN/audit-resources.py" "$MPK_RUN"
python "$MPK_RUN/check-identical-graphs.py" "$MPK_RUN"
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/check-zero-roles.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
i=0
# Fixed order: three fresh processes for each of five controls; no selection.
for kind in reference sync state split unified unified split state sync reference state reference unified sync split;do
 i=$((i+1));policy=fifo;unified=0;identity=none
 case "$kind" in
 reference) cached="$reference";;
 sync) cached="$MPK_RUN/compile-sync/compiled";identity=sync;;
 state) cached="$MPK_RUN/compile-state/compiled";identity=state;;
 split) cached="$MPK_RUN/compile-split/compiled";policy=dynamic_state;identity=zero_split;;
 unified) cached="$MPK_RUN/compile-unified/compiled";policy=dynamic_state;identity=zero_unified;unified=1;;
 esac
 run_case "repeat-$i-$kind" "$policy" 8 0 0 0 reuse 10 30 "$cached" 0 0 0 100 "$unified" 0 "$identity"
done
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/check-zero-roles.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
for profile_mode in osprofile profile;do
 for kind in reference unified;do
  policy=fifo;unified=0;identity=none
  if [ "$kind" = unified ];then policy=dynamic_state;unified=1;identity=zero_unified;fi
  if [ -n "${SLURM_JOB_END_TIME:-}" ] && [ "$((SLURM_JOB_END_TIME - $(date +%s)))" -lt 240 ];then echo "PROFILE_DEFERRED $profile_mode-$kind";continue;fi
  run_case "$profile_mode-$kind" "$policy" 8 0 0 0 "$profile_mode" 10 1 "" 0 0 0 100 "$unified" 0 "$identity"
 done
done
python "$MPK_RUN/check-identical-graphs.py" "$MPK_RUN"
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/check-zero-roles.py" "$MPK_RUN"
python "$MPK_RUN/check-completeness.py" "$MPK_RUN"

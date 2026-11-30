#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:30:00
#SBATCH -J team24-aot-search
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/compiler-hillclimb-20261123-27/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/compiler-hillclimb-20261123-27"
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
 if [ -n "$cached" ];then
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
for kind in math communication reductions;do
 python "$MPK_RUN/apply-compiled-plan.py" "$reference" "$MPK_RUN/compiled-$kind" "$MPK_RUN/search/$kind"
done
run_case compile-reference fifo 8 0 0 0 reuse 10 30 "$reference" 0 0 0 100 0 0 none
for kind in math communication reductions;do
 run_case "screen-$kind" fifo 8 0 0 0 reuse 10 30 "$MPK_RUN/compiled-$kind" 0 0 0 100 0 0 none
done
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/check-plan-graphs.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
python "$MPK_RUN/select-candidate.py" "$MPK_RUN"
chosen=$(cat "$MPK_RUN/selected-name.txt")
candidate="$MPK_RUN/compiled-$chosen"
i=0
# Six counterbalanced fresh-process pairs. Screening invocations excluded.
for kind in reference candidate candidate reference reference candidate candidate reference reference candidate candidate reference;do
 i=$((i+1));cached="$reference";if [ "$kind" = candidate ];then cached="$candidate";fi
 run_case "repeat-$i-$kind" fifo 8 0 0 0 reuse 10 30 "$cached" 0 0 0 100 0 0 none
done
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/check-plan-graphs.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
cached_profile="$PSCRATCH/team24-mpk/runs/fifo-identity-20261123-26/profile-reference/compiled"
if [ ! -f "$cached_profile/mpk_launcher_rank0.cpython-311-x86_64-linux-gnu.so" ];then cached_profile="";fi
run_case profile-reference fifo 8 0 0 0 profile 10 1 "$cached_profile" 0 0 0 100 0 0 none
if [ -f "$MPK_RUN/profile-reference/compiled/task_graph_rank0.json" ];then
 python "$MPK_RUN/apply-compiled-plan.py" "$MPK_RUN/profile-reference/compiled" "$MPK_RUN/profile-compiled-candidate" "$MPK_RUN/search/$chosen"
 run_case profile-candidate fifo 8 0 0 0 profile 10 1 "$MPK_RUN/profile-compiled-candidate" 0 0 0 100 0 0 none
fi
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/check-plan-graphs.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
python "$MPK_RUN/check-completeness.py" "$MPK_RUN"

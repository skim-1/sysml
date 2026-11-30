#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:30:00
#SBATCH -J team24-confirm
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/scheduler-confirmation-20261122-16/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/scheduler-confirmation-20261122-16"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export MPK_LOCAL_REDUCE_READY=1
unset TEAM24_LOCAL_READY
cd "$MPK_RUN";trap 'code=$?;echo "$code" > "$MPK_RUN/exit-code.txt"' EXIT
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")');caseid=0
run_case() {
 name=$1;policy=$2;sched=$3;loans=$4;batch=$5;stable=$6;mode=$7;warm=$8;repeats=$9;cached=${10:-}
 caseid=$((caseid+1));out="$MPK_RUN/$name";mkdir "$out";cd "$out"
 export TEAM24_MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000 + caseid)) MPK_QUEUE_PUBLISH_BATCH="$batch" MPK_STABLE_ROOT_ASSIGNMENT="$stable"
 export NVCC_PREPEND_FLAGS="";unset TEAM24_ASSIGNED_SM_PROFILER
 if [ "$mode" = profile ];then
  export TEAM24_ASSIGNED_SM_PROFILER=1
  export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
 fi
 python - "$name" "$policy" "$sched" "$loans" "$batch" "$stable" "$mode" <<'PY'
import sys,json,time
name,policy,sched,loans,batch,stable,mode=sys.argv[1:]
json.dump(dict(name=name,policy=policy,schedulers=int(sched),loans=int(loans),batch=int(batch),stable=int(stable),mode=mode,start_epoch=time.time()),open('case-config.json','w'),indent=2)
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
run_case compile-baseline fifo 8 4 0 0 compile 5 12
run_case compile-coordinator coordinator_fifo 8 4 0 0 compile 5 12
run_case compile-publish4 fifo 8 4 4 0 compile 5 12
run_case compile-lending1 dynamic_state 8 1 0 0 compile 5 12
run_case compile-noinline dynamic_sync 12 4 0 0 compile 5 12
run_case compile-stable fifo 8 4 0 1 compile 5 12
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
python "$MPK_RUN/select-candidates.py" "$MPK_RUN"
i=0
for key in baseline candidate1 candidate2 candidate2 candidate1 baseline baseline candidate1 candidate2 baseline;do
 i=$((i+1));line=$(awk -v k="$key" '$1==k' "$MPK_RUN/selected.tsv");read -r key policy sched loans batch stable cached <<< "$line"
 run_case "repeat-$i-$key" "$policy" "$sched" "$loans" "$batch" "$stable" reuse 10 20 "$cached"
done
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
for key in baseline candidate1;do
 if [ -n "${SLURM_JOB_END_TIME:-}" ] && [ "$((SLURM_JOB_END_TIME - $(date +%s)))" -lt 480 ];then echo "PROFILE_DEFERRED $key";continue;fi
 line=$(awk -v k="$key" '$1==k' "$MPK_RUN/selected.tsv");read -r key policy sched loans batch stable cached <<< "$line"
 run_case "profile-$key" "$policy" "$sched" "$loans" "$batch" "$stable" profile 0 1
done
if [ -z "${SLURM_JOB_END_TIME:-}" ] || [ "$((SLURM_JOB_END_TIME - $(date +%s)))" -ge 480 ];then
 run_case profile-noinline dynamic_sync 12 4 0 0 profile 0 1
fi
python "$MPK_RUN/analyze-profile.py" "$MPK_RUN"
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"

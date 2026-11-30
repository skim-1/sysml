#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=128
#SBATCH -t 00:30:00
#SBATCH -J team24-mechanism
#SBATCH -o /pscratch/sd/r/rb895/team24-mpk/runs/runtime-mechanism-20261124-29/slurm-%j.log
set -eo pipefail
source "$PSCRATCH/team24-mpk/activate-multigpu.sh"
export MPK_RUN="$PSCRATCH/team24-mpk/runs/runtime-mechanism-20261124-29"
export MIRAGE_HOME="$MPK_RUN/source" MIRAGE_ROOT="$MPK_RUN/source"
export PYTHONPATH="$MIRAGE_HOME/python:$PSCRATCH/team24-mpk/multigpu-deps:$PYTHONPATH"
export MPK_LOCAL_REDUCE_READY=1 MPK_QUEUE_PUBLISH_BATCH=0 MPK_STABLE_ROOT_ASSIGNMENT=0
export MPK_SKIP_READY_SLEEP=0 MPK_FAST_EMPTY_SIGNALS=0 MPK_GPU_LOCAL_POLL=0
export MPK_UNIFIED_LENDING=0 MPK_LEND_CHUNK_ROWS=0
unset TEAM24_LOCAL_READY
cd "$MPK_RUN"
trap 'code=$?;echo "$code" > "$MPK_RUN/exit-code.txt"' EXIT
prompt=$(python -c 'print("Explain how a GPU executes tasks. "*12,end="")');caseid=0
run_case() {
 local name kind mode cap entry cached warm repeats out policy identity code
 local -a command launch
 name=$1;kind=$2;mode=$3;cap=$4;entry=$5;cached=$6;warm=${7:-10};repeats=${8:-30}
 caseid=$((caseid+1));out="$MPK_RUN/$name";mkdir "$out";cd "$out"
 export TEAM24_MASTER_PORT=$((12000 + SLURM_JOB_ID % 10000 + caseid + ${TEAM24_PORT_OFFSET:-0})) MPK_QUEUE_PREFETCH_CAP="$cap" MPK_ZERO_STATIC_ENTRY="$entry"
 policy=fifo;identity=none
 if [ "$kind" = zero ];then policy=dynamic_state;identity=zero_split;fi
 if [ "$kind" = sync ];then identity=sync;fi
 export MPK_IDENTITY_CONTROL="$identity" MPK_NSYS_CAPTURE=0 TEAM24_SM_SCHEDULER_ONLY=0 NVCC_PREPEND_FLAGS=""
 unset TEAM24_ASSIGNED_SM_PROFILER
 if [ "$mode" = nsys ];then export MPK_NSYS_CAPTURE=1;fi
 if [ "$mode" = profile ];then
  export TEAM24_ASSIGNED_SM_PROFILER=1 NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$PSCRATCH/team24-mpk/sm-profiler/cuda"
 fi
 python - "$name" "$kind" "$mode" "$cap" "$entry" "$policy" "$identity" <<'PY'
import sys,json,time,os
name,kind,mode,cap,entry,policy,identity=sys.argv[1:]
json.dump(dict(name=name,kind=kind,mode=mode,prefetch_cap=int(cap),static_entry=int(entry),policy=policy,identity_control=identity,
    workers=100,schedulers=8,loans=0,communication_buffers=2,lm_head_partitions=100,start_epoch=time.time()),open('case-config.json','w'),indent=2)
PY
 nvidia-smi -q -d CLOCK,POWER,TEMPERATURE > gpu-state.txt 2>&1 || true
 command=(python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage --model Qwen/Qwen3-8B --prompt "$prompt"
 --max-num-batched-requests 1 --max-num-pages 2 --max-seq-length 118 --max-new-tokens 3
 --benchmark-warmup "$warm" --benchmark-repeats "$repeats" --queue-policy fifo --runtime-policy "$policy"
 --worker-blocks 100 --lm-head-partitions 100 --scheduler-blocks 8 --lending-blocks 0 --communication-buffers 2
 --snapshot-dir "$out/snapshots" --save-tokens "$out/output.json")
 if [ -n "$cached" ];then ln -s "$cached" "$out/compiled";command+=(--load-compiled "$cached");else command+=(--output-dir "$out/compiled");fi
 if [ "$mode" = profile ];then command+=(--assigned-sm-profiler --assigned-save-all-trials --trace-name "$out/assigned");fi
 launch=(mpirun --stdin none --mca ras '^slurm' --host localhost:4 -np 4 --bind-to none)
 if [ "$mode" = nsys ];then
  export NSYS_SYSTEM_ID="team24-$SLURM_JOB_ID-$caseid"
  launch+=(nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --output="$out/nsight.rank%q{OMPI_COMM_WORLD_RANK}")
 fi
 echo "START $name $(date -Is)"
 set +e;timeout -k 10 420 "${launch[@]}" "${command[@]}" > run.log 2>&1;code=$?;set -e
 python "$MPK_RUN/cleanup-ranks.py" "$MIRAGE_HOME/demo/qwen3/demo.py"
 echo "$code" > exit-code.txt;echo "DONE $name code=$code $(date -Is)";cd "$MPK_RUN"
 if [ "$code" -ne 0 ];then return "$code";fi
}
fifo="$PSCRATCH/team24-mpk/runs/scheduler-confirmation-20261122-16/compile-baseline/compiled"
zero="$PSCRATCH/team24-mpk/runs/fifo-identity-20261123-26/compile-split/compiled"
sync="$PSCRATCH/team24-mpk/runs/fifo-identity-20261123-26/compile-sync/compiled"
run_case compile-reference fifo reuse 16 0 "$fifo"
run_case compile-bestzero zero reuse 16 0 "$zero"
# Three fixed process blocks, profiling cached binaries; no CUPTI kernel replay.
i=0
for kind in fifo sync zero zero sync fifo fifo zero sync;do
 i=$((i+1));cached="$fifo";if [ "$kind" = zero ];then cached="$zero";elif [ "$kind" = sync ];then cached="$sync";fi
 run_case "nsys-$i-$kind" "$kind" nsys 16 0 "$cached" 10 3
done
run_case compile-identity zero compile 16 0 ""
run_case compile-prune zero compile 16 1 ""
for cap in 4 8 20;do run_case "compile-prefetch$cap" zero compile "$cap" 0 "";done
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/check-identical-graphs.py" "$MPK_RUN"
python "$MPK_RUN/check-runtime-configs.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
python "$MPK_RUN/select-candidate.py" "$MPK_RUN"
read -r selected cap entry < "$MPK_RUN/selected-config.txt"
candidate="$MPK_RUN/$selected/compiled"
i=0
for kind in reference candidate candidate reference reference candidate candidate reference reference candidate candidate reference;do
 i=$((i+1));cached="$zero";use_cap=16;use_entry=0
 if [ "$kind" = candidate ];then cached="$candidate";use_cap="$cap";use_entry="$entry";fi
 run_case "repeat-$i-$kind" zero reuse "$use_cap" "$use_entry" "$cached"
done
python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
python "$MPK_RUN/check-identical-graphs.py" "$MPK_RUN"
python "$MPK_RUN/check-runtime-configs.py" "$MPK_RUN"
python "$MPK_RUN/summarize-latency.py" "$MPK_RUN"
python "$MPK_RUN/check-completeness.py" "$MPK_RUN"
# Export/CPU analysis follows the allocation. Full assigned traces fit only if
# six minutes remain; otherwise the next mechanism job collects the two traces.
if [ -n "${TEAM24_ALLOCATION_END_EPOCH:-${SLURM_JOB_END_TIME:-}}" ] && [ "$(( ${TEAM24_ALLOCATION_END_EPOCH:-${SLURM_JOB_END_TIME:-0}} - $(date +%s)))" -ge 360 ];then
 baseline_profile="$PSCRATCH/team24-mpk/runs/zero-split-confirmation-20261123-28/profile-candidate/compiled"
 run_case profile-reference zero profile 16 0 "$baseline_profile" 10 1
 run_case profile-candidate zero profile "$cap" "$entry" "" 10 1
 python "$MPK_RUN/analyze-correctness.py" "$MPK_RUN"
 python "$MPK_RUN/check-identical-graphs.py" "$MPK_RUN"
 python "$MPK_RUN/check-runtime-configs.py" "$MPK_RUN"
else echo "ASSIGNED_PROFILES_DEFERRED";fi

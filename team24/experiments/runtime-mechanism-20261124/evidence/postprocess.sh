#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/runtime-mechanism-20261124-29
py=/pscratch/sd/r/rb895/team24-mpk/env/bin/python
trap 'code=$?;echo "$code" > "$run/postprocess-exit-code.txt"' EXIT
source /pscratch/sd/r/rb895/team24-mpk/activate-multigpu.sh >/dev/null 2>&1
deadline=$(( $(date +%s) + 14400 ))
while [ ! -f "$run/nsys-9-sync/exit-code.txt" ];do
 if [ "$(date +%s)" -ge "$deadline" ];then echo "Timed out waiting for queued profiling cases";exit 1;fi
 if [ -f "$run/exit-code.txt" ];then echo "GPU job ended before Nsight cases completed";exit 1;fi
 sleep 15
done
cd "$run"
"$py" analyze-nsight.py "$run" > nsight-analysis.log 2>&1
while [ ! -f "$run/completeness-validation.json" ];do
 if [ "$(date +%s)" -ge "$deadline" ];then echo "Timed out waiting for bare confirmation";exit 1;fi
 if [ -f "$run/exit-code.txt" ];then echo "GPU job ended before full bare validation";exit 1;fi
 sleep 15
done
"$py" analyze-holdout.py "$run" > holdout-analysis.log 2>&1
"$py" choose-validated-parent.py "$run" > validated-parent.log 2>&1
while [ ! -f "$run/exit-code.txt" ];do sleep 10;done
test "$(cat "$run/exit-code.txt")" = 0
"$py" audit-resources.py "$run" > resource-analysis.log 2>&1
if [ -f "$run/profile-candidate/output.json" ];then
 "$py" analyze-profile.py "$run" > profile-analysis.log 2>&1
 "$py" analyze-wait-causes.py "$run" > wait-causes-analysis.log 2>&1
fi

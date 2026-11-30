#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/local-queue-study-20261124-30
previous=/pscratch/sd/r/rb895/team24-mpk/runs/runtime-mechanism-20261124-29
py=/pscratch/sd/r/rb895/team24-mpk/env/bin/python
trap 'code=$?;echo "$code" > "$run/postprocess-exit-code.txt"' EXIT
source /pscratch/sd/r/rb895/team24-mpk/activate-multigpu.sh >/dev/null 2>&1
deadline=$(( $(date +%s) + 10800 ))
while [ ! -f "$run/exit-code.txt" ]; do
 if [ "$(date +%s)" -ge "$deadline" ];then echo 'Timed out waiting for GPU study';exit 1;fi
 if [ -f "$previous/exit-code.txt" ] && [ "$(cat "$previous/exit-code.txt")" != 0 ];then echo 'Previous cohort failed';exit 1;fi
 sleep 15
done
test "$(cat "$run/exit-code.txt")" = 0
cd "$run"
"$py" analyze-holdout.py "$run" > holdout-analysis.log 2>&1
"$py" audit-resources.py "$run" > resource-analysis.log 2>&1
if [ -f "$run/profile-candidate/output.json" ];then
 "$py" analyze-profile.py "$run" > profile-analysis.log 2>&1
 "$py" analyze-wait-causes.py "$run" > wait-causes-analysis.log 2>&1
 "$py" check-profile-ownership.py "$run" > profile-ownership.log 2>&1
fi

#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/zero-split-confirmation-20261123-28
py=/pscratch/sd/r/rb895/team24-mpk/env/bin/python
trap 'code=$?;echo "$code" > "$run/postprocess-exit-code.txt"' EXIT
deadline=$(( $(date +%s) + 3600 ))
while [ ! -f "$run/exit-code.txt" ];do
 if [ "$(date +%s)" -ge "$deadline" ];then echo "Missing completed GPU driver status";exit 1;fi
 sleep 10
done
test "$(cat "$run/exit-code.txt")" = 0
cd "$run"
"$py" analyze-holdout.py "$run" > holdout-analysis.log 2>&1
"$py" analyze-profile.py "$run" > profile-analysis.log 2>&1
"$py" analyze-wait-causes.py "$run" > wait-causes-analysis.log 2>&1
"$py" check-profile-ownership.py "$run" > profile-ownership.log 2>&1
"$py" freeze-evidence.py "$run" > freeze.log 2>&1

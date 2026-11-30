#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/fifo-identity-20261123-26
py=/pscratch/sd/r/rb895/team24-mpk/env/bin/python
deadline=$(( $(date +%s) + 1200 ))
while [ ! -f "$run/exit-code.txt" ];do
 if [ "$(date +%s)" -ge "$deadline" ];then echo "Missing completed GPU driver status";exit 1;fi
 sleep 10
done
test "$(cat "$run/exit-code.txt")" = 0
cd "$run"
"$py" analyze-profile.py "$run" > profile-analysis.log 2>&1
"$py" analyze-wait-causes.py "$run" > wait-causes-analysis.log 2>&1
"$py" analyze-identity.py "$run" > identity-analysis.log 2>&1
"$py" freeze-evidence.py "$run" > freeze.log 2>&1
echo 0 > postprocess-exit-code.txt

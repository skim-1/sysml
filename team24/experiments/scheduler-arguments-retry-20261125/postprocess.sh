#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/scheduler-arguments-retry-20261125-52
py=/pscratch/sd/r/rb895/team24-mpk/env/bin/python
trap 'code=$?;echo "$code" > "$run/postprocess-exit-code.txt"' EXIT
source /pscratch/sd/r/rb895/team24-mpk/activate-multigpu.sh >/dev/null 2>&1
deadline=$(( $(date +%s) + 10800 ))
while [ ! -f "$run/exit-code.txt" ]; do
 if [ "$(date +%s)" -ge "$deadline" ];then echo 'Timed out waiting for GPU study';exit 1;fi
 sleep 15
done
test "$(cat "$run/exit-code.txt")" = 0
"$py" "$run/audit-resources.py" "$run" > "$run/resource-analysis.log" 2>&1
if [ -f "$run/profile-candidate/output.json" ];then
 "$py" "$run/analyze-profile.py" "$run" > "$run/profile-analysis.log" 2>&1
 "$py" "$run/analyze-compute-bounds.py" "$run" > "$run/wait-causes-analysis.log" 2>&1
 "$py" "$run/check-profile-ownership.py" "$run" > "$run/profile-ownership.log" 2>&1
fi

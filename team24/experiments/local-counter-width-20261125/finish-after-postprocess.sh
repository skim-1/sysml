#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/local-counter-width-20261125-60
py=/pscratch/sd/r/rb895/team24-mpk/env/bin/python
trap 'code=$?;echo "$code" > "$run/finalize-exit-code.txt"' EXIT
end=$(( $(date +%s) + 10800 ))
while [ ! -f "$run/postprocess-exit-code.txt" ];do
 if [ "$(date +%s)" -ge "$end" ];then echo 'Timed out waiting for postprocess';exit 1;fi
 sleep 20
done
test "$(cat "$run/postprocess-exit-code.txt")" = 0
"$py" "$run/prepare-source-audit.py" "$run"
"$py" "$run/freeze-evidence.py" "$run"

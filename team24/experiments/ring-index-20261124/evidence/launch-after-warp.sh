#!/bin/bash
set -eo pipefail
run=/pscratch/sd/r/rb895/team24-mpk/runs/ring-index-20261124-32
deadline=$(( $(date +%s) + 10800 ))
while squeue -h -j61942671 -o '%T' 2>/dev/null | grep -qE 'PENDING|RUNNING|CONFIGURING|COMPLETING';do
 if [ "$(date +%s)" -ge "$deadline" ];then echo 'Timed out waiting for prior allocation to end';exit 1;fi
 sleep 10
done
while [ ! -f "$run/preflight/validation.json" ];do
 if grep -q Traceback "$run/preflight.log";then echo 'Ring preflight failed';exit 1;fi
 if [ "$(date +%s)" -ge "$deadline" ];then echo 'Missing ring preflight';exit 1;fi
 sleep 10
done
printf 'Prior GPU allocation released; starting the independent ring-index study\n'
exec salloc --immediate=60 -A m4999_g -C 'gpu&hbm40g' --gpus=4 -N1 --cpus-per-task=128 -q interactive -t 01:30:00 srun --mpi=none -N1 -n1 -c128 bash "$run/run-allocation.sh"

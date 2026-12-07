#!/bin/bash
# Pack /tmp/team24-sk2799 (env, MPK builds, NVSHMEM, profiler) into one tarball on $PSCRATCH.
# Written to a temporary name and renamed, so a job starting mid-pack never reads a partial file.
set -euo pipefail
out=$PSCRATCH/team24-mpk/team24-sk2799-tmp.tar
cd /tmp
tar --exclude team24-sk2799/pkgs --exclude team24-sk2799/pipcache --exclude team24-sk2799/pipcache2 \
    -cf $out.partial team24-sk2799
mv -f $out.partial $out
ls -la $out

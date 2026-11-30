# Excluded, incomplete validation attempt

Job `61852468` ran the anchor and first candidate process, then stopped iterating because MPI consumed the input file used by the shell's `while read` loop. Slurm reported exit 0, but this was not the planned eight-pair experiment. Its timings are excluded from the final confirmation.

The records and exact submitted script are preserved here. The corrected run, job `61853059`, reads the order into an array before MPI starts, uses `--stdin none`, and requires all 16 holdouts plus the anchor to exist with complete rank records. The completeness check rejects this incomplete attempt.

See the [completed validation report](../worker-capacity-validation-20261123/README.md).

# Stopped at user's request

User asked to defer further work and explain the bug. Both GPU allocations were canceled; do not resume experiments until requested.

- First run/job 61487949: dynamic 96 stalled. Confirmed bug: borrowed worker re-entry restored next_task_pos but reset last_task_pos to zero. Empty-queue detection uses equality; a nonzero read cursor with a zero cached tail bypassed reload and could reuse stale descriptors. Corrected initialization to last_task_pos[i] = next_task_pos[i]. Added CPU regression/protocol checks.
- First timeout also left MPI ranks alive, causing hierarchy startup EADDRINUSE on port 12355. First job canceled. Fixed run uses per-case TEAM24_MASTER_PORT and cleanup-ranks.py matching the exact experiment demo path and own UID after mpirun exits.
- Fixed run/job 61488692: stall removed; dynamic 96 failed output consistency between warmup and the next invocation. Warmup rank0 tokens were [151667,198,99692], whereas FIFO reference was [151667,198,32313]. Exact later failing trial tokens were not included in the error message. Counters for first warmup showed 17 role calls and 5287 tasks on each of logical workers 92-95, matching CPU expectations.
- Root cause of the output inconsistency is NOT established. Do not claim a confirmed synchronization, NVSHMEM ordering, or data-race cause. Need actual task-ID checks and intermediate/numerical comparisons before performance claims.
- Dynamic 100 compiled, completed its initial repetitions and produced FIFO-reference tokens, with 17 role calls and 5083 tasks each on workers96-99. This is limited initial evidence, not general correctness or an accepted performance result. Check logs/summary for later repeats before interpreting.
- Hierarchical admission compiled, completed initial repetitions, matched reference tokens; each rank reported 18 admissions and last epoch18. It is a coarse GPU0 graph-pass admission coordinator above local FIFO schedulers, not a full global ready-task scheduler.
- Coordinator FIFO 96/12 initial repetitions completed. Other controls/repeats may have advanced; retrieve final logs on resume. User canceled before full evaluation/analysis.

Remote directories:
/pscratch/sd/r/rb895/team24-mpk/runs/dynamic-hierarchical-20261117-01
/pscratch/sd/r/rb895/team24-mpk/runs/dynamic-hierarchical-20261117-02

Local implementation/source overlays, fixed batch script, protocol checks and raw-CSV analyzer are in this directory. FIFO stays the default. Local source is ahead of last remote frozen fixed overlay only if further edits are made; at stop, re-entry fix and unique-port changes were included in source-overlay-fixed.tar.gz.

Relevant source files:
work/mirage/include/mirage/persistent_kernel/dynamic_roles.cuh
work/mirage/include/mirage/persistent_kernel/persistent_kernel.cuh
work/mirage/include/mirage/persistent_kernel/runtime_header.h
work/mirage/include/mirage/persistent_kernel/mpk_atoms.cuh
work/mirage/python/mirage/mpk/persistent_kernel.py
work/mirage/demo/qwen3/demo.py
work/mirage/demo/qwen3/assigned_sm_adapter.py
work/mirage/tests/check_runtime_alternatives.py

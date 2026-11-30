# Dynamic lending code audit and task-identity diagnostic

Two independent code reviews checked the added lending implementation and the task/runtime assumptions. No additional confirmed cause of the observed dynamic corruption was found. The earlier restored-cursor bug is fixed; full lending still fails numerical correctness. Passing zero-lending controls narrow the trigger to the full lending configuration, not a specific faulty instruction.

## Checks completed

- `dynamic_roles.cuh`: dispatch partitions match original round-robin semantics for supported event types; logical borrowed-worker mapping is consistent. W96/S12/L4 uses logical permanent workers 0–91, scheduler physical CTAs 92–103, and borrowed logical workers 92–95 on physical CTAs 100–103.
- Epoch queue bounds are published by the relevant queue owner with release/acquire ordering. They need not be published by the borrowing CTA itself.
- `execute_worker`: finite return occurs only after exhausting the prefetched batch; asynchronous descriptor copies are waited on before use. The saved read cursor and restored cached tail now agree.
- The existing post-compute barrier precedes thread-0 completion signaling; thread 0 must finish signaling before joining the finite-return barrier. Caller barriers are uniform. No evidence supports adding a barrier arbitrarily as the fix.
- Actual Ampere Qwen task dispatch uses explicit tensor pointers and task metadata rather than physical `blockIdx.x` to choose compute tiles.
- Exact FIFO replay of four measured graphs across 17 passes passed 940,032 send-order checks. Every local send precedes that worker’s partial argmax. One partial per worker gates final reduction and local END_GRAPH. Therefore, preparation cannot update per-pass metadata before old sends finish **if real execution preserves those FIFO queues**. See `check-end-drain.py` and `end-drain-check.json`.
- First-tile attention/MLP source reuse is ordered across the global data graph. See `check-source-reuse.py` and `source-reuse-check.txt`. This checks those concrete first-tile cases, not every buffer or workload.

## Separate real defect, not the current explanation

`execute_worker` declares `queue_idx` private per thread, but only thread 0 changes it while polling. Other threads then use their own unchanged value when loading tasks. If queue 1 is selected, the block can mix queue sources. This code is inherited from baseline. The current experiments have zero remote schedulers, so queue 1 is not populated; this does not explain the observed current corruption. It has not been patched as an unrelated claimed fix.

A suspicious 96-worker LM-head tail predicate also affects baseline checks and cannot explain corruption with aligned 100-worker tiles.

## Diagnostic submitted

Job `61512070`, remote `/pscratch/sd/r/rb895/team24-mpk/runs/dynamic-task-ledger-20261117-10`.

The frozen diagnostic source adds:

1. A per-task, per-iteration exactly-once completion ledger.
2. The logical worker that executes each task, checked against exact FIFO replay.
3. A word-by-word check that the shared task descriptor matches immutable global `all_tasks` before execution; a mismatch prints its task/epoch/worker and traps.

No scheduling policy, compute kernel or block barrier is changed by this diagnostic. It adds diagnostic memory traffic and changes timing; timings must not be used for speed claims. A passing diagnostic alone is not proof that an intermittent race is fixed.

The cases are FIFO with 100 workers/8 scheduler CTAs and dynamic_state with 100 workers/12 scheduler CTAs/4 loans, plus a fresh-process reuse of the dynamic compilation. Both configurations use 108 physical CTAs, the original single communication buffer, the same 115-token prompt, and 12 invocations per process. Using 100 workers avoids the separate 96-worker LM-head tail concern.

All source modifications are confined to a diagnostic clone. Hard-linked originals were preserved using atomic file replacement. `add-task-ledger.py`, `run-ledger.sh`, and `analyze-ledger.py` record the changes and exact commands. Local patch-anchor and Python compilation checks passed. Job completed in 3:58. Dynamic corruption reproduced despite exact task counts, correct worker ownership and passing descriptor guards. See `README.md` and `task-ledger-analysis.json` for completed results.

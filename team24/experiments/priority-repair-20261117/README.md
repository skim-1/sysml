# Repairing the static priority regression

**Finding:** preserving the original communication order removes the modeled regression, but both tested repairs produce exactly the original FIFO task queues. Neither is a new speedup candidate. FIFO remains the best measured policy for this workload so far; this does not prove global optimality.

## Why the priority score went wrong

The score measured the remaining path through data dependencies. Actual execution also has resource-order constraints: one worker must finish the earlier task in its FIFO queue before starting the next. A graph can remain dependency-valid and deadlock-free while those extra constraints create a much longer serialized path.

A verified example from the prior GPU experiment is GPU 0, worker 16. Priority ordering places remote-dependent reduction 306 before send 114. Reduction 306 waits for data from other GPUs; send 114 supplies GPU 2's reduction 297. The worker can therefore wait for incoming data while delaying an outbound send another GPU needs. This ordering was observed in all 17 profiled passes. It is not evidence that NVLink's bandwidth changed.

The earlier fixed-duration one-pass model includes those worker-queue edges:

| Schedule | Queue-constrained chain with the same training weights |
|---|---:|
| FIFO | 8.032992 ms |
| Failed critical-path priority | 10.028864 ms |

The uninstrumented measured latencies were 154.699 ms and 218.411 ms, respectively. The model and hardware timings have different scopes and must not be treated as equal predictions.

## Repairs screened now

We added optional host-planner constraints; runtime GPU behavior and the CLI are unchanged. These are CPU screening options, not newly benchmarked GPU policies.

1. **Preserve the communication subsequence.** Within each worker's original task set, preserve the relative order of sends, reductions, and remote-dependent tasks. Allow other tasks to move as the dependency-valid priority calculation permits.
2. **Anchor communication positions.** Keep those tasks at their original positions, permitting priority changes only within intervening compute segments.

Both planners retain task IDs, descriptors and worker assignment. Added constraints follow the original FIFO order, and the independent graph-plus-queue acyclicity check validates the resulting plan.

| Candidate | Changed queue positions across all four GPUs | Queue-constrained model chain |
|---|---:|---:|
| Communication subsequence guard | **0** | 8.032992 ms |
| Communication-position anchors | **0** | 8.032992 ms |

Both reconstruct FIFO exactly. This means the repaired heuristic selects FIFO on this graph. It does **not** prove these constraints mathematically force FIFO or that no other assignment could improve execution. A new GPU run with identical tables would reproduce the identity-control experiment, rather than test a different schedule.

Synthetic tests confirm the guards prevent a reduction overtaking an earlier send while still permitting independent compute-task reordering on a graph where it is available. Therefore the zero-change result is not a globally disabled priority function.

## What is the proper next decision?

- Keep FIFO active; the failed priority policy remains opt-in for reproduction.
- Reject candidates whose graph-plus-worker-queue model becomes worse, rather than checking only correctness or the dependency-only bound. A favorable model is still insufficient to prove hardware improvement.
- Require any future scheduling proposal to preserve outbound progress and identify a specific delay it could remove. Earlier stealing, bitmap and resource-count results have not established a substantial gain on this workload.
- Changing worker assignment or coordinating communication across GPUs remains a different experiment. These repairs do not test those ideas, and we cannot honestly call any untested option the absolute best.

No further GPU benchmark was submitted in this screening step. No claim of improved latency is made.

## Implementation and evidence

- `work/mirage/python/mirage/mpk/dispatch_order.py`: optional `communication_guard="subsequence"` / `"anchors"` in the host planner; default is unchanged.
- `work/mirage/tests/check_dispatch_order.py`: tests of communication inversions and allowed compute reordering.
- `communication-guards.patch`: planner changes relative to the completed priority experiment.
- `screening-results.json`: comparisons and validity checks.
- `subsequence-plan.json`, `anchors-plan.json`: exact proposed tables, both equal to identity.

Commands run from the project directory:

```sh
work/plot-env/bin/python outputs/priority-repair-20261117/screen-repairs.py
work/plot-env/bin/python work/mirage/tests/check_dispatch_order.py
python3 -m py_compile work/mirage/python/mirage/mpk/dispatch_order.py
git -C work/mirage diff --check
```

Training weights remain the earlier FIFO trials 1–3, with sends weighted zero because receiver-arrival duration is unmeasured. No new tuning on the slow policy's measured durations was performed.

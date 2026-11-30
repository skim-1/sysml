# Local reduction input ordering

`check-local-reduce-order.py` checks every local reduction's own-GPU producer against the complete four-rank task-data DAG and exact per-worker FIFO edges. It reproduces the 48-scheduler-warp round-robin partition and scheduler-0 BEGIN rotation across 17 passes. It does not use measured durations.

| Workers | Local reductions checked per pass | Missing own-producer path, data only | Missing own-producer path, data + FIFO |
|---|---:|---:|---:|
| 96 | 18,432 | 18,432 | 17,568 |
| 100 | 18,432 | 18,432 | 17,856 |

Counts are identical in all 17 passes. They describe missing ordering guarantees, not observed races or performance percentages. The 100-worker assignment models the dynamic runtime's 12 scheduler blocks; a static 100-worker + 12-block configuration would exceed the 108-SM physical budget.

A concrete borrowed-worker example exists even with 96 workers. On rank 0, first pass, first attention phase:

- Task 94 computes the local `attn_proj_out` tile at byte offset 7296, on borrowed logical worker 92.
- Local reduction task 350 reads that tile on permanent worker 60.
- Its dependency is the remote event at index 128, signaled by task 272 on each of ranks 1, 2, 3.
- Neither the global task-data dependencies nor the FIFO queue edges force local task 94 to finish before local task 350 starts.

For 100 workers: local producer task 98 on borrowed worker 96 supplies reduction task 354 on permanent worker 52. Its remote event at index 132 is signaled by task 284 on the other ranks, with no own-producer ancestor.

The runtime reduction reads the own-GPU contribution as well as remote contributions. Therefore remote arrival alone is insufficient readiness. This is a concrete graph-ordering defect and a plausible explanation for failures when local producers are delayed by lending. Actual read-before-write must still be verified by the GPU producer-output and reduction-input capture; graph reachability alone does not establish that the unsafe schedule occurred.

Files:

- `local-reduce-order-summary.json`: compact per-pass counts and concrete witnesses, including borrowed producers.
- `local-reduce-order-proof.json`: same information plus every missing (rank, reduction, producer) pair for all 17 passes.
- `task-graphs-w100.tar.gz`: input 100-worker graphs.
- 96-worker graphs: `../trace-attribution-20261109/graphs/four-long-task_graph_{0..3}.json`.

Run: `work/plot-env/bin/python outputs/dynamic-stage-capture-20261117/check-local-reduce-order.py --passes 17` from the project workspace.

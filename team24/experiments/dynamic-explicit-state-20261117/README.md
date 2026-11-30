# Explicit worker-state diagnostic

Four A100s, job `61504874`. Every case used FIFO task queues and the original single communication buffer. Six fresh MPI process groups ran 16 identical invocations each. The explicit-state candidate restores worker inlining and gives the thread block ownership of its shared descriptor/queue state.

| Case | Incorrect invocations / 16 |
|---|---:|
| 1-fifo-w100-b1 | 0 |
| 2-dynamic_state-w100-b1 | 9 |
| 3-dynamic_state-w96-b1 | 3 |
| 4-dynamic_sync-w100-b1 | 5 |
| 5-dynamic_state-w100-b1 | 11 |
| 6-dynamic_sync-w100-b1 | 10 |

All four ranks agree on incorrect tokens, so rank trials are not independent. The candidate still corrupts outputs, including after reusing its compiled kernel. The FIFO control passed. Event-counter totals still reconcile, showing why task counts and a single passing invocation are insufficient correctness checks.

This candidate is not a fix. No dynamic speedup or valid latency comparison can be claimed from these diagnostics. The next isolated control allows zero lending blocks, retaining surrounding runtime changes while disabling actual role switching.

`state-test-analysis.json` retains per-rank/trial tokens, counter checks and numerical comparisons. `run-state-test.sh` is the exact experiment driver. Snapshot binaries and generated CUDA/compiled kernels remain under `/pscratch/sd/r/rb895/team24-mpk/runs/dynamic-explicit-state-20261117-07`.

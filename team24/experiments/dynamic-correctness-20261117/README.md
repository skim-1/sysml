# Dynamic-role correctness diagnostics

This is a correctness investigation, not a performance result. Existing frozen kernels from the second dynamic/hierarchy experiment were reused. Seven fresh MPI process groups ran eight identical invocations each, on four GPUs. The diagnostics preserve mismatching trials rather than suppressing or discarding them.

| Case | Worker count | Extra MPI barrier before request reset | Mismatching invocation indices on each rank |
|---|---:|---|---|
| FIFO | 96 | No | None |
| Dynamic, process A | 96 | No | None |
| Dynamic, process B | 96 | Yes | 0 |
| Dynamic, process C | 96 | Yes | 0 |
| Dynamic, process D | 96 | No | 0, 4, 5, 6 |
| Dynamic | 100 | No | 0–7 |
| Hierarchical admission | 96 | No | None |

All four ranks agreed on each invocation's generated tokens, including incorrect outputs. The FIFO reference is `[151667, 198, 32313]`. Incorrect dynamic outputs include `[9370, 1773, 220]` and `[37065, 37065, 37065]`, so this is not merely a small measured-latency difference. Passing one short process is insufficient to establish correctness.

The extra reset barrier does not resolve the issue. Its failure also means a purely between-request explanation is insufficient; some failures occur on the first invocation of a fresh process.

## Follow-up status

The preparation-stream synchronization test did not fix corruption. Later two-buffer and explicit worker-state tests also failed. See `../dynamic-buffer-fix-20261117/README.md` and `../dynamic-explicit-state-20261117/README.md` for completed results. The description below records the original next-test hypothesis, not a confirmed fix.


`outputs/dynamic-init-sync-20261117/` contains the next test: complete each GPU's `prepare_kernel` with `cudaStreamSynchronize` before the existing host NVSHMEM barrier permits kernels to start. Worker task execution and role-switch logic are unchanged. This is a hypothesis test, not yet a confirmed fix.

NVIDIA documents that host-side NVSHMEM barriers do not substitute for GPU-side completion: https://docs.nvidia.com/nvshmem/api/latest/gen/api/collectives.html

## Artifacts

- `diagnostics-summary.json`: all trial tokens, mismatch indices and role counters.
- `run-diagnostics.sh`: exact run commands; job 61501497 completed with exit 0 in 3:41.
- `summarize-diagnostics.py`: checks every rank against FIFO, rather than comparing only with a potentially wrong first trial.
- `demo-before.py`: Python benchmark driver before diagnostic logging changes.

The CLI `--diagnose-output` is explicitly diagnostic. Normal runs still fail on output changes, but now preserve the failing trial and include actual/expected tokens in the error. `--sync-before-reset` tests a host barrier outside the timed execution.

Remote directory: `/pscratch/sd/r/rb895/team24-mpk/runs/dynamic-correctness-20261117-03`.

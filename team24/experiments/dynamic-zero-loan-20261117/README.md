# Zero-lending diagnostic: completed

Four A100 GPUs, 115 formatted prompt tokens, three generated tokens, FIFO queues, one communication buffer. Every case ran 12 identical invocations. Original FIFO and coordinator-only FIFO use 96 workers + 12 scheduler blocks; the dynamic controls retain that same physical configuration by setting lending blocks to zero. No block switches roles in these controls.

| Case | Wrong token invocations / 12 | Same-prefix final RMSNorm differs from FIFO (rank trials) |
|---|---:|---:|
| 1-fifo-w96-b1 | 0 | 0 / 48 |
| 2-coordinator_fifo-w96-b1 | 0 | 0 / 48 |
| 3-dynamic_sync-w96-b1 | 0 | 0 / 48 |
| 4-dynamic_state-w96-b1 | 0 | 0 / 48 |

## Interpretation

Both zero-lending dynamic variants pass these token checks and match captured same-prefix final activations. The full four-lending-block configurations fail in earlier runs. This narrows the trigger to the full lending configuration, but does not isolate a specific bad instruction. Actual role handoff, different physical block placement, or a latent ordering race exposed by changed execution timing remain possible. This is not proof that dynamic reassignment itself is unsound.

The surrounding dynamic runtime and the shared-state candidate work in these zero-lending controls. Extra communication buffers and explicit block-owned state did not fix the full dynamic configuration. Do not claim dynamic speedups while its correctness remains unresolved.

## Limits

Only captured final tensors are compared, not every intermediate task. All four ranks agree on tokens, so 48 rank trials are only 12 independent invocations per case. The existing 96-worker partial-argmax consistency check flags baseline FIFO as well as the controls, even though selected final tokens and captured full logits agree. That separate baseline issue is not established as the dynamic corruption cause.

## Reproducibility

Job `61505024` completed the two FIFO controls. Its zero-lending attempts stopped before GPU execution because an additional C++ validation guard rejected zero. They are not numerical failures. Job `61505454` reran the two zero-lending cases after relaxing that guard in a separate frozen diagnostic source clone. It completed with exit 0 in 3:26. Production validation was not changed.

- `run-zero-test.sh`: original driver; `run-zero-test-fixed.sh`: corrected zero-lending rerun.
- `zero-test-analysis.json`: complete rank/trial analysis.
- `diagnostic-logs.tar.gz`: trial logs, metadata, exact commands and summaries.
- Remote: `/pscratch/sd/r/rb895/team24-mpk/runs/dynamic-zero-loan-20261117-08` (controls) and `dynamic-zero-loan-20261117-09` (corrected test). Snapshot binaries and generated kernels remain there.

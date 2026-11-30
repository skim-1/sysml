# Communication-buffer diagnostic: not a fix

Job `61503935`, four A100 GPUs. Each case ran 12 identical invocations in a fresh MPI process group. FIFO queue ordering was retained. These are correctness diagnostics; the snapshot timings must not be used for performance claims.

Two buffers separate attention and MLP communication storage. They do not add a communication task, tensor copy or reduction. The change adds 256 KiB of storage per GPU. Whether performance changes requires a separate valid benchmark.

| Case | Incorrect invocations / 12 |
|---|---:|
| 1-fifo-w100-b1 | 0 |
| 2-fifo-w100-b2 | 0 |
| 3-dynamic_sync-w100-b1 | 5 |
| 4-dynamic_sync-w100-b2 | 3 |
| 5-dynamic_sync-w96-b2 | 12 |
| 6-dynamic_sync-w100-b2 | 12 |

All four ranks agree on the incorrect tokens; they are not independent failures. Both FIFO controls passed. Dynamic execution fails with one or two communication buffers, including reused compilations. Therefore, separating these buffers does not fix the current dynamic correctness problem.

The CPU graph check finds missing ordering edges for reuse of the original single buffer. That is a structural observation, not proof that an overwrite caused the observed GPU corruption. Final-layer reduction snapshots matched sums of the captured four producer outputs; they did not establish the first corrupting operation.

Artifacts: `buffer-test-analysis.json` contains every rank/trial check; `run-buffer-test.sh` contains exact commands; `check-buffer-lifetimes.py` and `buffer-lifetime-proof.json` contain the separate graph-ordering check.

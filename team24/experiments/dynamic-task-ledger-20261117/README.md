# Task identity diagnostic: completed

Job `61512070` completed with exit 0 in 3:58. Three fresh MPI process groups ran 12 invocations each on four GPUs. FIFO used 100 workers/8 scheduler CTAs; dynamic_state used 100 workers/12 scheduler CTAs/4 loans. Both have 108 physical CTAs, FIFO task queues and one communication buffer. These diagnostics change timing and are not performance measurements.

| Case | Incorrect token invocations / 12 | Bad per-task counts | Wrong assigned workers | Descriptor guard failures |
|---|---:|---:|---:|---:|
| FIFO control | 0 | 0 | 0 | 0 |
| Dynamic, freshly compiled | 4 | 0 | 0 | 0 |
| Dynamic, reused compilation in fresh process | 0 | 0 | 0 | 0 |

Matching tokens is insufficient: captured final RMSNorm values differed from FIFO in 9/9 eligible same-prefix invocations in the freshly compiled dynamic case and 12/12 in the reused case. Eligibility requires the same first two generated tokens and the same 17 graph passes. The FIFO control matched its captured reference.

## What this establishes

The failure reproduced despite every task completing exactly once in the expected iteration and on its expected logical worker. No word-level task descriptor guard fired. Thus missing/duplicate task identities, wrong logical ownership, or descriptors corrupted when checked do not explain these reproduced failures. This does not check every thread's register state or prove all tensor data is correct. Instrumentation can change timing, but it did not eliminate the failure.

## Next diagnostic

Capture intermediate values at successive model stages and find the first difference from FIFO on identical inputs. In particular capture local projection outputs before sends and reduction outputs before reuse, indexed by graph iteration and layer. If all four producer contributions match but a reduction differs, examine communication visibility, signaling and receive-buffer lifetime at that boundary. If producer outputs already differ, trace that compute task's inputs and previous stage. Only then change the implicated ordering or synchronization, rerun correctness across fresh processes, and benchmark without diagnostic instrumentation.

This result does not yet prove a specific missing dependency, bad barrier or faulty math kernel.

## Analysis correction

The initial offline ownership replay incorrectly forced all original FIFO control events onto scheduler 0. Original FIFO routes END_GRAPH by the completing worker, whereas the experimental runtimes force coordinator 0. Correcting that replay removed every false FIFO ownership flag. GPU code and measurements were unchanged. `task-ledger-analysis-before-replay-fix.json` preserves the original checker output; `analyze-ledger.py` and `task-ledger-analysis.json` contain the corrected analysis. Remote corrected analyzer is named `analyze-ledger-corrected.py`.

## Files

`task-ledger-summary.csv`: invocation counts without counting four rank replicas as independent. `task-ledger-analysis.json`: complete per-rank trial checks. `CODE_AUDIT.md`: independent source-review findings. `add-task-ledger.py`: diagnostic-only source changes. `run-ledger.sh`: exact GPU commands. `check-end-drain.py`/`end-drain-check.json`: 940,032 FIFO ordering checks. `check-source-reuse.py`: scoped source-buffer checks.

Full generated kernels, logs and binary snapshots remain at `/pscratch/sd/r/rb895/team24-mpk/runs/dynamic-task-ledger-20261117-10`.

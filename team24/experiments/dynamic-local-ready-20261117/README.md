# Local readiness fix: diagnostic validation completed

Job `61514979` completed successfully in 9:39. Same four-GPU, 115-token prompt; 100 workers; 108 physical CTAs. Each case ran six invocations in a fresh MPI process group.

| Case | Wrong token invocations | Rank trials with different stage outputs | Local-input mismatches |
|---|---:|---:|---:|
| 1-fifo-w100-b1 | 0/6 | 0/24 | 0 |
| 2-dynamic_state-w100-b1-g0 | 0/6 | 8/24 | 8 |
| 3-dynamic_state-w100-b1-g1 | 0/6 | 0/24 | 0 |
| 4-dynamic_state-w100-b1-g1 | 0/6 | 0/24 | 0 |
| 5-dynamic_state-w100-b2-g1 | 0/6 | 0/24 | 0 |

With the local wait enabled, all three dynamic cases match the FIFO reference at every captured valid output stage. The unchanged dynamic control still has different internal outputs despite matching generated tokens. This A/B result supports the missing local-readiness dependency as a cause of the reproduced corruption. The single-buffer fixed cases pass; a second communication buffer is not required to resolve this observed failure.

This is workload-specific diagnostic evidence, not a universal correctness proof or performance benchmark. Fingerprints can collide and capture code alters timing. Four rank replicas are not independent invocations. The next test uses the integrated fix with in-kernel ledger/fingerprint instrumentation removed.

The integrated source now enables the local readiness check by default for dynamic runtime modes, validates the map of reduction inputs to producer completion events, and rejects incompatible cached kernels. See `../local-ready-integration-20261122/`.

Exact commands and isolated edits: `run-local-ready.sh`, `add-local-ready-guard.py`. Full results: `stage-analysis-fast.json`, `task-ledger-analysis.json`, `slurm-61514979.log`. Large snapshots and generated kernels remain at `/pscratch/sd/r/rb895/team24-mpk/runs/dynamic-local-ready-20261117-12`.

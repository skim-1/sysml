# FIFO identity diagnostics

Completed Perlmutter job **61894074**. These controls separate some of the runtime changes made for scheduler lending. They are diagnostics, not a new successful scheduling policy.

## Uninstrumented results

| Control | Median of three process medians (ms) | Process range (ms) |
|---|---:|---:|
| Original FIFO | 156.268 | 155.488–156.280 |
| Prepare sync only | 156.167 | 155.080–156.439 |
| Shared worker state only | 155.392 | 154.843–155.648 |
| Zero-lending split path | 153.658 | 153.410–154.590 |
| Zero-lending unified path | 157.856 | 157.411–158.413 |

![Fresh-process results](identity-latency.png)

| Control minus FIFO | Mean paired difference (ms; positive is slower) | Descriptive 95% t interval (ms) |
|---|---:|---:|
| Prepare sync only | -0.117 | [-0.835, 0.601] |
| Shared worker state only | -0.718 | [-2.722, 1.286] |
| Zero-lending split path | -2.126 | [-4.788, 0.536] |
| Zero-lending unified path | 1.881 | [0.244, 3.519] |

Only three process blocks were collected for each comparison. These intervals are descriptive, with four comparisons and no multiplicity adjustment. Repeated invocations inside one process are not independent experiment replicates. The split control is an unconfirmed performance lead; its interval includes no benefit.

## What the controls change

Every primary control uses 100 workers, eight scheduler CTAs, the same per-worker FIFO queues, and the original control-event routing. Sync adds only the prepare-stream synchronization. State adds the explicit shared worker-state interface. Split and unified retain their dynamic runtime machinery but lend zero scheduler blocks. Restoring the original control routing matters: dynamic variants normally pin control events to scheduler 0, which also changes worker assignment across iterations.

All four ranks have identical worker-by-task assignments over all 17 passes in the full FIFO and zero-lending unified traces.

The results do not support shared worker state or prepare synchronization alone as explanations for the full active-lending regression. Zero-lending unified is slower in this small experiment, but its difference is much smaller than the earlier active-lending slowdown. Active lending also changes worker assignment, resource counts and phase handoffs; subtracting these timings does not isolate any one of those effects.

Static compiled resources are in `compiler-resource-audit.json`. Stack allocation and instruction counts are not measurements of executed spills or instruction-cache misses. No such causal claim is made.

## Instrumentation scopes

| Scope/case | Single measured max-rank invocation (ms) | Warmups |
|---|---:|---:|
| osprofile-reference | 157.221 | 10 |
| osprofile-unified | 156.901 | 10 |
| profile-reference | 190.200 | 10 |
| profile-unified | 194.200 | 10 |

The assigned `leepoly/sm-profiler` is unchanged. Scheduler-only mode disables worker marker call sites while keeping scheduler markers. Both scopes use ten warmups. These are separate instrumented binaries and one measured invocation each; their timings must not be substituted for the uninstrumented comparison.

Full tracing produces invocation times around 190–194 ms in these captures, while scheduler-only tracing is around 157 ms. This illustrates why a full-trace delay cannot automatically be treated as an equally large delay in the bare run. These differences also include compilation and execution perturbations, not an isolated timer-call cost.

## Correctness and workload

All **3,536 rank/trial checks** pass: output tokens, event counters, partial argmax, final reductions, and bitwise agreement with FIFO for the selected final active-row logits, RMSNorm, attention-reduction and MLP tensors. This is agreement with FIFO on this workload, not an independent complete-model reference test.

Qwen3-8B, four A100s on one node, batch 1, 115 formatted input tokens, three generated tokens, and 17 graph passes. Each uninstrumented process has ten warmups and 30 measured invocations. Head partitions remain 100; two alternating receive buffers and the local-reduction readiness guard remain enabled. The active-lending anchor is excluded from the primary control comparisons.

## Evidence

`run-identity.sh` and `submitted-script.sh` record the actual commands. `identity-summary.json` contains process medians, paired differences and ownership checks. `correctness-analysis.json`, `completeness-validation.json`, `identical-task-graphs.json`, `zero-role-validation.json` and the profiler replay summaries contain validation details. `source-sha256.json` freezes source, libraries, profiler version and raw trace identities. Source snapshots have no Git history; no base-source commit is asserted.

Remote run: `/pscratch/sd/r/rb895/team24-mpk/runs/fifo-identity-20261123-26`.

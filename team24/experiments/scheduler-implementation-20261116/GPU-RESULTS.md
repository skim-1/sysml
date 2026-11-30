# First GPU test: ready bitmap and producer priority

The new policy runs, but it was slower than FIFO in this first one-GPU experiment. All measured generated tokens matched.

## Workload and method

Qwen3-8B on one A100-SXM4-40GB, batch 1. The prompt was `What is 2+2?`: 36 input tokens after chat formatting, with three generated tokens. Each policy had a separate kernel build, one warm-up and five consecutive measured trials. The job used a shared-node GPU allocation on `nid001941`.

CUDA events measured uninstrumented invocation latency. The assigned leepoly/sm-profiler then captured five FIFO traces and five combined-policy traces in a separate job. These timings cover prefill plus decode, excluding input resets.

## Uninstrumented results

| Policy | Mean (ms) | Trial range (ms) | Latency change |
| --- | ---: | ---: | ---: |
| FIFO | 98.334 | 98.290–98.364 | baseline |
| Ready-first + cached bitmap | 115.348 | 115.261–115.406 | +17.30% |
| Ready-first + cached bitmap + producer priority | 116.180 | 116.118–116.252 | +18.15% |

![Uninstrumented policy latency](gpu-run/policy-latency.png)

The combined policy added 17.846 ms, or 18.15% latency, relative to FIFO. Producer priority added 0.831 ms beyond ready-first in these runs. This comparison does not isolate bitmap cost from ready-first selection: both are introduced together. These are initial observations from one build per policy, not a broad performance conclusion.

## What the assigned profiler shows

Values below are summed worker-phase durations divided by 96, averaged over five traces per policy. They account for worker time; they are not independent serial wall-time penalties. The actor span is measured from the first recorded worker start to the last worker end.

| Instrumented category (ms/worker) | FIFO | Combined policy |
| --- | ---: | ---: |
| Compute tasks | 68.716 | 65.461 |
| Selected-task dependency poll | 33.359 | 1.421 |
| Ready selection and waiting | 0.000 | 53.590 |
| Block barrier | 0.307 | 0.306 |
| Queue/load | 0.573 | 0.618 |
| Completion signaling | 1.347 | 1.326 |
| Other | 2.799 | 3.931 |
| Actor span (ms) | 107.101 | 126.653 |

![Instrumented worker phases](gpu-run/policy-phase-accounting.png)

Polling plus selection/wait increased from 33.359 to 55.012 ms/worker, while measured compute-task time decreased from 68.716 to 65.461 ms/worker. The instrumented span increased by 19.552 ms. This accounting points to the new readiness/selection path rather than increased compute-task duration.

However, selection event 7 includes scanning blocked candidates, choosing a task, sleeping/backoff, and necessary waiting for inputs. We cannot label its entire 53.590 ms as avoidable scheduler overhead. The original dependency wait is still retained before execution for memory ordering. Comparing only the old polling category would misleadingly suggest an improvement, because most waiting moved into selection. Instrumented and uninstrumented durations must be reported separately.

## Validation and limits

- All three uninstrumented policies compiled with CUDA 12.9 and completed. Five measured trials per policy matched FIFO token IDs: `[151667, 198, 32313]`. These also match the previous saved baseline.
- Both profiled policies matched tokens across all five measured trials. All 10 traces had 96 worker lifetimes, no phase overlaps, contained phase ranges and profiler counters within capacity.
- CPU checks had already covered bitmap ownership/retention, control/iteration fences, priorities for all 10 saved graphs, policy build flags, metadata and profiler registration.
- This is generated-token agreement, not full tensor/logit numerical validation or exhaustive concurrency checking.
- This test covers one model, one short prompt, one batch size and one GPU. The new policy has not been run on four GPUs.
- The bitmap is worker-local and caches readiness. Blocked candidates still need checks. Priorities use local unweighted downstream chains and exclude remote edges.

## Interpretation and next experiment

The initial implementation should not replace FIFO. Its extra selection/checking path outweighs any benefit on this workload, which is consistent with the earlier observation of no same-queue ready-tail/head-blocking events in the one-GPU controls. The experiment does not prove that every readiness bitmap or producer-priority design is ineffective.

Before extending the performance claim, separate necessary input waiting from active scan/select/backoff costs. Then test a lower-cost selection path or a producer-published readiness structure with explicit iteration handling. Four-GPU tests and full numerical validation remain necessary before claiming the alternative works across the assignment matrix.

## Evidence and commands

GPU jobs: `61425109` (uninstrumented) and `61425320` (assigned-profiler traces), both completed with exit code 0. The queued four-GPU debug request `61425008` was canceled before starting and replaced by the single-GPU allocation. No GPU jobs remain running.

Remote run directory: `/pscratch/sd/r/rb895/team24-mpk/runs/queue-policy-20261116-01`.

- `one-gpu-smoke/{fifo,ready,ready_priority}/output.json`: output tokens and measured CUDA-event trials.
- `one-gpu-smoke/smoke-summary.json`: aggregate uninstrumented results.
- `one-gpu-profiled/{fifo,ready_priority}/assigned.trial-00.csv` through `assigned.trial-04.csv`: raw assigned-profiler ranges.
- Matching `assigned.trial-XX.validation.json`: export validation. The last trace also has official profiler JSON/Perfetto exports.
- `gpu-analysis.json` and `analyze-gpu-run.py`: all per-trial accounting and reproducible analysis.
- Build command lines are preserved in each `run.log`; generated CUDA source and kernel metadata are in each `compiled/` directory.
- `run-on-perlmutter-shared.sh` and `run-profile-comparison.sh`: actual batch scripts. The source snapshot and checksum list are in the evidence archive.

Commands submitted from the login node:

```bash
sbatch run-on-perlmutter-shared.sh
sbatch --dependency=afterok:61425109 run-profile-comparison.sh
python3 analyze-gpu-run.py /pscratch/sd/r/rb895/team24-mpk/runs/queue-policy-20261116-01
```

Raw archive: [queue-policy-gpu-evidence.tar.gz](gpu-run/queue-policy-gpu-evidence.tar.gz).
Archive SHA-256: `9b3bf68496b3f55e4eafdf0cae0c5ce7ec89ed12c88bd59a6b5bfe4f2cb61040`.

Follow-up: the [115-token experiment](../scheduler-long-20261116/LONG-PROMPT-RESULTS.md) also completed; the unchanged combined policy was 17.23% slower than FIFO.

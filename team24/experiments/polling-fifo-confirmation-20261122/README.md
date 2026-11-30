# FIFO scheduler-count confirmation

Job `61816614` completed successfully. Lowering the static scheduler count did not establish a latency improvement at a fixed 100-worker compute pool.

All cases use Qwen3-8B, four A100s, batch 1, a formatted 115-token prompt, three generated tokens, two communication buffers and the local-producer readiness fix. There are 10 warmups and 30 measured invocations per process. Each latency sample is the maximum CUDA-event duration across the four ranks; host final-tensor copies occur afterward.

| Screening configuration | Median ms |
|---|---:|
| FIFO, 8 scheduler blocks | 156.439 |
| FIFO, skip sleep after successful poll | 155.403 |
| FIFO, 4 scheduler blocks | 154.902 |
| FIFO, 2 scheduler blocks | 155.946 |

Four scheduler blocks advanced to fresh-process confirmation. Screening samples were not used as confirmation evidence.

| Holdout | Four process medians, ms | Median of process medians |
|---|---|---:|
| FIFO, 8 schedulers | 156.287, 155.286, 155.108, 156.349 | 155.787 |
| FIFO, 4 schedulers | 156.177, 157.555, 156.206, 154.929 | 156.191 |

The candidate is 0.405 ms slower by these medians; the ranges overlap. Two adjacent pairs favor each side. All 1,928 captured rank-trials, including two profiled invocations, pass the recorded numerical checks. Token agreement alone was not the acceptance criterion.

The assigned SM-profiler captures are accounted for in `profile-accounting.json`. Their four-rank mean actor spans are 223.132 ms for eight schedulers and 223.396 ms for four. These instrumented timings cannot be compared directly with the roughly 155–157 ms uninstrumented measurements.

`run-confirm.sh` is the actual Slurm-submitted script, recovered from Slurm. `planned-with-gpu-scope.sh` was an edited queued-file version that Slurm did not execute; the scope experiment was run separately as job `61817099`. The selector's interface was corrected before execution to match the submitted script. No scope candidate was measured in this job.

The compact evidence archive contains raw trials, configuration records, logs, validation records and sampled timelines. Full profiler traces and binary snapshots remain in `/pscratch/sd/r/rb895/team24-mpk/runs/polling-fifo-confirmation-20261122-18`.

This test freed scheduler SMs without adding compute workers. The subsequent [fixed-task-graph capacity test](../worker-capacity-20261122/README.md) uses those SMs for larger worker pools while keeping the same compute tasks.

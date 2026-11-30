# Scheduling alternatives: what we implemented and measured

November 16, 2026. Qwen3-8B, batch 1, **115 input tokens and three generated tokens**, one or four A100-SXM4-40GB GPUs on a Perlmutter node.

This round implemented a **producer-published local readiness bitmap** and tested **static scheduler/worker resource configurations**. It did not implement work stealing, a new cross-GPU hierarchy, or dynamic block-role switching.

The bitmap prototype was slower. Resource tuning produced only small observed latency changes, with visible process-to-process variation. These results do not establish a large scheduler speedup for this workload.

## Which assignment options are worth pursuing?

| Listed alternative | Status in this round | What the evidence supports |
| --- | --- | --- |
| Per-SM queues with work stealing | Not implemented | Earlier traces found very short same-queue head-blocking windows. Safe stealing would need new ownership handling, including descriptors already prefetched by workers. It cannot accelerate tasks already executing. Lower priority unless stronger critical ready-work starvation is demonstrated. |
| Hierarchical scheduling across GPUs | Not implemented | The runtime already has local/remote scheduling components. A new hierarchy needs evidence of avoidable dispatch delay on cross-GPU producer chains; the current global dependency model does not establish that delay. |
| Readiness bitmap in place of scanning | **Local producer-published prototype implemented and tested** | Correct generated tokens in these tests, but 27.15% higher pilot latency on four GPUs. This rejects this prototype on this workload, not every bitmap design. Remote dependencies still use NVSHMEM/counters. |
| Dynamic reassignment between scheduling and compute | **Static precursor experiments only** | Fewer scheduler blocks preserved similar latency; moving four blocks to workers changed latency by about 0.60% in repeats. Neither experiment switches roles during a kernel. A full dynamic design remains unimplemented. |

## 1. Producer-published local readiness bitmap

The earlier prototype built its ready mask by repeatedly checking candidate counters. This version gives each local event one bit for each graph pass. When the last local producer completes the required trigger count, it atomically sets that pass's bit.

Workers consult these bits for local candidate readiness. They keep FIFO order when the head is ready and otherwise select the earliest ready task in their bounded descriptor buffer. This policy has no producer-priority comparison. It does not steal work from other workers.

Important implementation details:

- Separate bit pages for graph passes prevent a later pass from reusing a stale ready bit. Pages are cleared before each invocation's workers launch.
- The final producer publishes the bit, rather than every producer doing so.
- The original selected-task acquire/counter check remains for data visibility and correctness.
- Remote dependencies retain the existing nonblocking signal eligibility check and NVSHMEM wait. This is **not a complete remote-event bitmap**.
- Current support is one offline request, with a bounded number of graph passes. Mixed batches and other serving modes are not validated.
- The prototype also changes selection to a FIFO-head fast path. Comparing it with the old ready-priority version does not isolate the benefit of bit publication alone.

MPK's baseline checks the dependency of its current FIFO task; it does not scan a large global ready list. The new implementation adds publication and selection work to a baseline whose readiness path is already simple.

## 2. Resource-count experiments

A scheduler block contains **four scheduler warps**. The default A100 configuration is 96 worker blocks plus 12 scheduler blocks, totaling 108 blocks resident on distinct SMs in the traces.

We tested 12, 8, 4 and 2 scheduler blocks while holding workers at 96. This isolates dispatch-resource count: the task graph remains identical, but freed SMs do not automatically become additional workers.

We also tested **100 workers plus 8 scheduler blocks**, retaining the 108-block budget. That changes worker-dependent LM-head and partial-argmax tiling. It therefore tests a combined static redistribution/tiling configuration, not a pure scheduler-count change. The graph grows from 29,940 to 29,948 tasks, including control tasks.

These are static launch configurations. Dynamic reassignment would require safe coordination when a scheduler CTA hands its SM to compute, preservation of scheduler state, and safe work ownership. Reducing a launch parameter is not that implementation.

## Initial uninstrumented results

One warm-up and five measured trials per configuration. The statistic is the maximum CUDA-event invocation duration over ranks for each paired trial, then its mean. No GPU timestamp subtraction is used.

| Four-GPU configuration | Mean invocation latency (ms) |
| --- | ---: |
| FIFO, 96 workers / 12 scheduler blocks | 158.849 |
| Published local bitmap, 96 / 12 | 201.977 |
| FIFO, 96 / 8 | 155.894 |
| FIFO, 96 / 4 | 156.849 |
| FIFO, 96 / 2 | 156.352 |
| FIFO, 100 / 8 | 155.049 |

The bitmap is **27.15% slower** than the pilot baseline. On one GPU, FIFO averaged **246.641 ms** and the bitmap **268.404 ms**, an **8.82% latency increase**.

The four-GPU pilot baseline's first measured trial was **172.800 ms**, followed by approximately 155.2–155.8 ms. Other resource settings also had slow first trials. We retain all five trials and do not treat the pilot's apparent resource gains as the final verdict.

![Initial trials](initial-four-gpu-results.png)

## Held-out resource comparisons

We loaded each configuration's saved kernel with compatibility validation, used three warm-ups and ten measured trials per fresh process, and ran A–B–B–A order. There are two process blocks, totaling 20 measured invocations, per setting.

| Comparison | Baseline mean (ms) | Alternative mean (ms) | Relative latency change |
| --- | ---: | ---: | ---: |
| Fixed workers: 96/12 versus 96/8 | 155.323 | 154.826 | **−0.32%** |
| Static redistribution: 96/12 versus 100/8 | 155.192 | 154.267 | **−0.60%** |

These two comparisons ran in different allocations; each comparison uses its own same-allocation control. The 100/8 result includes changed task tiling.

The differences are small relative to variation between process blocks. For example, fixed-worker baseline process means were 154.864 and 155.782 ms; the two 8-scheduler process means were 154.741 and 154.912 ms. More independent runs would be needed before presenting a reliable general speedup.

![Held-out process blocks](held-out-repeats.png)

## Assigned SM-profiler diagnostics

We captured two measured traces per rank for four configurations in one complete diagnostic allocation: **32 rank traces** total. Every trace passed worker-count, range containment, phase nonoverlap, and profiler-capacity checks. SM-ID sets also confirmed distinct worker/scheduler placements and the expected number of SMs for each role.

Values below are phase sums divided by the configuration's worker count and averaged over ranks and trials. They are time-accounting quantities, not independent serial wall-time penalties.

| Instrumented category (ms/worker) | FIFO 96/12 | Local bitmap 96/12 |
| --- | ---: | ---: |
| Compute tasks | 58.569 | 56.117 |
| Communication tasks | 19.151 | 18.246 |
| Original dependency poll | 92.721 | 6.553 |
| Ready selection and waiting | 0.000 | 138.626 |
| Completion signaling/publication | 4.664 | 4.940 |
| Queue/load | 1.648 | 1.754 |
| Block barrier | 1.560 | 1.559 |
| Other | 13.070 | 19.180 |

Polling plus selection/waiting grew from **92.721 to 145.179 ms/worker**. Signaling grew by only 0.276 ms/worker. The added publication atomic alone therefore does not account for the much larger observed change in waiting/selection time.

The source performs repeated candidate checks while blocked, and the selection timer includes checking, choosing, backoff, synchronization and necessary input waiting. Changed execution order can also alter producer progress. We have not isolated the active scan cost from these other effects, so the entire 138.626 ms must not be called avoidable scheduling overhead.

![Instrumented worker accounting](profiler-phase-accounting.png)

Scheduler event-processing fractions were approximately 5.23% of recorded scheduler lifetime at 12 blocks and 7.19% at 8 blocks in these diagnostic traces. Queue waiting dominates the rest, but an idle scheduler block still reserves resources; the fraction is not a direct measure of recoverable compute capacity.

Instrumentation changed the small configurations' timing ordering: the 8-scheduler traces were slower than the 12-scheduler traces even though the uninstrumented repeat mean was slightly lower. **Use uninstrumented latency for the performance verdict.** Trace categories explain observations and measurement limits; they do not replace that verdict.

## What changed in code

- `include/mirage/persistent_kernel/persistent_kernel.cuh`: local producer bit publication, worker bitmap lookup, pass-specific allocation/reset/free, and preserved counter acquire before task execution.
- `include/mirage/persistent_kernel/runtime_header.h`: optional bitmap fields.
- `include/mirage/persistent_kernel/queue_policy.h`: pass/word/bit indexing and policy ID 3.
- `python/mirage/mpk/persistent_kernel.py`: policy compile flag and resource metadata compatibility checks.
- `demo/qwen3/demo.py`: `--queue-policy published_bitmap`, `--scheduler-blocks`, `--worker-blocks`, and `--load-compiled`.
- CPU tests: bit boundaries, pass isolation, selection/ownership checks, compile flags and saved-resource mismatch rejection.

The underlying attention/GEMM kernel implementations were not edited. The 100-worker configuration changes generated tiling through existing worker-dependent graph construction.

## Validation and execution record

All initial configurations and both held-out comparisons matched generated token IDs across all measured trials and ranks. This is not a complete tensor/logit comparison, race proof, or general serving-mode validation. The CPU checks include 5,000 randomized bitmap-selection trials and word/pass indexing tests. The assigned profiler library remains unmodified; instrumentation is at MPK call sites.

Job **61437056** completed the eight pilot cases and the 100/8 held-out comparison. A change to the running profiling script caused a shell parse failure after the first profiling case; that job finished with a nonzero status. The benchmark data were preserved. Job **61438150** then completed the fixed-worker comparison and all four paired diagnostic configurations, with exit code 0. The comparative analysis uses the complete second-job traces, not the partial first-job profile.

## Reproduction and evidence

Remote run directory:

`/pscratch/sd/r/rb895/team24-mpk/runs/scheduling-alternatives-20261116-01`

- `1g-*` and `4g-*`: pilot run logs, generated code, compiled metadata, output tokens and per-rank timing trials.
- `repeats/`: A–B–B–A comparison of 96/12 and 100/8.
- `resource-count-repeats/`: fresh A–B–B–A comparison of 96/12 and 96/8.
- `profiled-complete/`: all 32 raw assigned-profiler CSV traces, last-trial JSON/Perfetto exports and validation files.
- `phase-analysis-cache/`: checked per-rank/per-trial phase accounting.
- `alternatives-analysis.json`: all summary values and task-graph hashes.
- `sm-placement-validation.json`: all 32 SM-placement checks.

Raw traces remain on Perlmutter. The compact evidence package contains source, drivers, generated metadata, measurements, accounting, validation and figures; it does not duplicate the approximately 30 GB diagnostic trace directory.

Commands used:

```bash
sbatch run-alternatives.sh
sbatch run-complete-profiles.sh
python3 analyze-alternatives.py /pscratch/sd/r/rb895/team24-mpk/runs/scheduling-alternatives-20261116-01
```

The first batch calls the saved-kernel repeat driver and profiling driver through `summarize-alternatives.py`. The second batch is a fixed standalone script. `repeat-fixed.sh` and the expanded profiling-driver draft were prepared but were not used for the final measurements.

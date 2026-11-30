# Further scheduler hill climbing

The previous sweep does not exhaust the useful designs. It mainly tested resource counts, publication, polling and particular priority/lending implementations. The next candidates should target different mechanisms and keep the tensor task graph fixed.

## First experiment: reduce the implementation cost of lending

Inspection of the existing compiled kernels found:

| Persistent kernel | Static instructions | Approximate text bytes | Registers/thread | Reported stack bytes |
|---|---:|---:|---:|---:|
| FIFO 100/8 | 11,080 | 177,280 | 255 | 368 |
| Dynamic 104/8 with 4 lenders | 21,288 | 340,608 | 255 | 896 |

Static local-load/store instruction counts are also higher in the lending kernel. These are compiler properties, not executed instruction counts or proof that spilling causes its slowdown. NVIDIA discusses register pressure and compiler placement of variables in its [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#register-pressure).

The code invokes the worker implementation once for permanent compute blocks and again inside the lending loop. Scheduler cursor/queue state also survives across compute. The isolated refactor in `../dynamic-unified-20261123/` uses one worker-execution call site and checkpoints scheduler state between phases. Task IDs, queue assignment, arithmetic and dependency checks are unchanged. CPU tests execute the actual phase helper through 17 checkpoint/restore cycles and test cache compatibility. GPU correctness and latency, not smaller code alone, decide whether it helps.

**Completed result:** job `61856815` passes 2,088 rank/trial numerical checks and 60 exact graph comparisons. The unified kernel has 13,568 static instructions, but four fresh processes per arm give 172.291 ms versus FIFO's 155.246 ms. It remains 10.98% slower. See the [completed report and charts](../dynamic-unified-20261123/README.md).

## New first-priority lead: hand off before publishing the whole graph

The new assigned-profiler traces expose a more specific lending restriction. In all 17 passes, each borrowed worker's first task is a send. Matching the 272 first sends across four ranks to the identical FIFO task IDs gives median confirmed-ready-to-execution intervals of **1,131.488 µs for lending versus 1.632 µs for FIFO**. Lending does not begin its first dependency check until a median 1,128.016 µs after local producers finish signaling. These are overlapping rank-local intervals from one instrumented invocation per configuration, not additive end-to-end latency savings.

The code first publishes the scheduler's entire graph-pass portion, then waits for the borrowed worker's published endpoint and switches to compute. Already-ready sends can wait for that whole-pass admission. The single-call-site refactor did not remove this rule. None of the selected first sends is on the relaxed modeled longest paths, which omit dispatch/admission costs, so we have not established how much uninstrumented runtime the delay determines.

The next lending design should test **bounded prefix publication and earlier compute handoff**, retaining FIFO order, exclusive ownership and unchanged tensor tasks. Resume scheduling after the borrowed worker consumes its finite prefix. Predeclare a small chunk-size sweep; verify per-phase endpoints, exactly-once execution, control/epoch boundaries and progress when inputs originate in another scheduling partition or GPU. A prefix must not strand a worker waiting for publication that can occur only after that same worker returns to scheduling. The current 17-pass CPU handoff test must be expanded to repeated partial phases. This proposal has not yet been implemented or benchmarked and may only recover FIFO performance.

## Candidate: group-local, batched work stealing (lower priority here)

A worker waiting on a dependency should be able to take compatible ready work from another queue. This reaches work beyond its own descriptor buffer. It targets a different limitation from worker-local ready-first selection.

Start with small groups of workers on the same GPU, bounded victim probes and batch claims. Preserve exclusive ownership, epochs, control-task order and the original acquire/wait path. Measure the cost of reserving batches and the amount of genuinely stealable ready work. Prefetched private tasks are already owned; stealing them requires an explicit transfer protocol. They cannot simply be executed a second time.

The [Tzeng–Patney–Owens GPU task-management work](https://www.nvidia.com/content/GTC/posters/2010/A06-Task%20Management-for-Irregular-Workloads-on-the-GPU.pdf) combines persistent execution with donation/stealing between local bins. [Troendle, Ta and Jang's concurrent-queue paper](https://par.nsf.gov/servlets/purl/10188451) motivates group proxies and batch queue operations to reduce contention. These supply design ideas; their workloads and reported improvements are not evidence of an MPK speedup.

Our [earlier trace-specific stealing analysis](../work-stealing-analysis-20261117/README.md) limits enthusiasm for this candidate. Confirmed overlap averages only 0.059 ms per rank for work not yet prefetched and 0.643 ms for already privately prefetched work. Those overlapping categories cannot be added as a saving. Candidates that fit a helper's wait disappear rapidly with assumed claim cost; qualifying tasks were short activations, not the dominant matrix/attention chain. Batched stealing is a distinct implementation to consider, but our present data do not justify ranking it first.

## Higher-priority next candidate: stall-triggered, complete-readiness selection

Our current ready-first path refreshes unknown eligible slots before selecting a task. It can therefore scan even when the oldest task is already ready. Its eligibility test checks the declared dependency; a reduction may then wait separately for its additional local producer. That extra wait preserves correctness but makes the earlier ready label incomplete.

A new fast path should keep FIFO behavior when the head is ready, probe a bounded look-ahead only after a stall, and check both local reduction input and remote readiness. Sweep probe frequency/window size and measure selection cost. This is a revised implementation, not another run of the old always-scan policy. [Atos](https://arxiv.org/abs/2112.00132) provides relevant evidence that scheduling granularity and kernel strategy require workload-specific tuning; it does not justify relaxing transformer dependencies.

Concrete implementation targets:

- `include/mirage/persistent_kernel/persistent_kernel.cuh`: put the bounded selection inside the existing thread-zero dependency-wait path, then broadcast the chosen descriptor through the existing block barrier. Avoid the old additional selector barrier on every task. Keep the original acquire/NVSHMEM waits before execution.
- `include/mirage/persistent_kernel/queue_policy.h`: preserve control-task/epoch boundaries and exactly-once execution of privately buffered tasks. Eligibility must include the reduction's local input as well as its declared remote event.
- `python/mirage/mpk/persistent_kernel.py` and `demo/qwen3/demo.py`: opt-in settings, default FIFO, and cache-mismatch rejection for window/probe settings.
- Assigned-profiler call sites/adapter: record bounded active-probe ranges separately from necessary input waiting. Worker event 4 is unused by the current worker adapter; the scheduler's event 4 belongs to a different actor buffer. Update the decoder rather than reusing nested local-guard event 7. A reordered policy also needs actual task-identity capture: the current deterministic FIFO replay cannot be reused unchanged.

Proposed screening grid, not executed: windows 2/4/8 and probes after 8/32 failed head checks, plus FIFO and the old ready policy as controls. Retain the current 100 workers, 8 schedulers, 100 head tiles, two buffers and 115-token workload. Reject failed tensor/ownership checks; select at most one candidate for a fixed fresh-process holdout. Check that reordered tasks do not introduce a buffer-reuse hazard. A lower polling number alone is not a performance verdict: the winning metric remains uninstrumented invocation latency.

## Another candidate: cooperative dispatch within a scheduler warp

The current scheduler uses only lane zero of each scheduler warp to publish tasks. Explore several lanes writing an assigned batch while preserving the exact per-worker order and exclusive writer ownership, then publish readiness with the required release ordering. Keep control processing on its existing path. This is different from our tested single-thread batch-publication policy: batching alone did not help.

This is an implementation hypothesis, not an established bottleneck or speedup. First measure dispatch cost in the assigned-profiler timelines, because a faster dispatch phase may barely affect a long dependency chain. The [MPK paper, sections 5.1–5.2](https://arxiv.org/html/2512.22219v1#S5) explains the runtime's event queues and complementary ahead-of-time/just-in-time launch costs. We retain the existing launch semantics and tensor graph while exploring how a dispatch batch is published.

## Completed CPU search: duration-aware queue placement

The previous static priority planner explicitly preserved worker assignment. We instead explored moving tasks between worker queues while preserving exact task counts, per-worker queue quotas, control positions and ascending task IDs within each queue. That keeps the union of data dependencies and FIFO edges acyclic.

This uses earliest-finish placement ideas inspired by [HEFT](https://openaccess.marmara.edu.tr/entities/publication/feba5344-0457-405a-8cb2-1d26f8963e33/full), adapted to MPK's fixed queue structure. It is not an implementation of canonical HEFT.

We evaluated 84 candidate placements across two searches: duration-aware greedy variants, wave-constrained variants, and critical-FIFO-edge swap mutations. Search used per-task median durations from two recorded profiles. The selected mutations slightly improved the one-pass objective, but failed the full 17-pass replay gate:

| Duration set | Original queue bound ms | Candidate bound ms |
|---|---:|---:|
| Reference profile | 171.865120 | 171.872608 |
| Second profile | 176.295520 | 176.298240 |

We rejected this plan for GPU testing. These are fixed-duration simulated bounds, not measured GPU latency. Both duration sets were used during search; neither is an independent statistical holdout. Fresh uninstrumented GPU trials are required for any candidate that passes the replay gate.

`assessment.json`, both `search-history-*.json` files, the optimizer scripts and `placement-plan-v2.json` preserve the completed search. `compiler-resource-audit.json` and `sass-audit.json` preserve the resource measurements that motivated the new lending refactor.

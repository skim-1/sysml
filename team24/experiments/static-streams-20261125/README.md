# Stable-root FIFO assignment

No reliable improvement established; keep the validated incumbent.

Allocation **61995515**, node `nid200401`, four A100s. **5,732 rank-trial numerical/config checks passed.** Selected `compile-stable`, mode 1.

Mean paired benefit **+0.397 ms**, descriptive 95% t interval **[-0.191,+0.984] ms**. Positive means faster. Incumbent median 143.761 ms; candidate median 143.572 ms.

![Fresh comparisons](fresh-confirmation.png)

## Hypothesis and implementation

The graph already contains the task order. We tested whether workers can read their own planned task IDs directly, avoiding scheduler event handling and queue writes/reads. Tensor task source, tile shapes, numerical math, descriptor layout, GPU buffer allocations and RuntimeConfig layout are unchanged. Dependency-counter acquire operations, the local-reduction guard, NVSHMEM waits, CTA barriers and completion increments are retained.

| Mode | Assignment | Task delivery |
|---:|---|---|
| 0 | Original rotating-root FIFO | Original scheduler queues |
| 1 | Stable-root FIFO control | Original scheduler queues |
| 2 | Same stable-root task sequence | Workers derive task IDs directly |

Mode 2 keeps the original 108-block physical launch and 100 compute workers. The eight scheduler slots return; they do not become additional compute workers. Existing private shared cursors track the local stream. An otherwise-unused scheduler producer cursor holds a stop epoch; the prepare kernel resets it each invocation. No new GPU buffer is introduced.

The first root task runs on worker 0; later roots run on worker 37 because the final END producer is worker 45 and routes to scheduler 11. END is not an all-task fence. Each worker finishes its local epoch before considering the next root or stop marker. After acquiring STOP, it reacquires ROOT so a stale earlier read cannot omit an already-published epoch. Batch preparation moves from the scheduler leader to the assigned root worker after that worker completes preceding local tasks. Full numerical and trace validation is required; a topological task list alone is insufficient.

CPU helper coverage, 119-epoch ordinary-task mapping and complete 17-epoch control/task-order replay passed before the GPU test. All three CUDA compile preflights passed. These checks are supporting evidence, not an independent full-model correctness proof.

Fresh confirmation applies only to the selected variant. The other variant has screening evidence only; do not claim it improved from the selected result.

## Workload and timing method

Dense Qwen3-8B, tensor parallelism across four A100s, batch 1. Raw prompt: `"Explain how a GPU executes tasks. " * 12`; 115 formatted prompt tokens, 3 generated tokens, 17 graph passes. Each GPU uses 100 workers, 8 configured scheduler slots, 100 LM-head partitions, 2 communication buffers and the local-reduction readiness guard.

Each bare process has 10 warmups and 30 measured invocations. Each invocation uses the maximum rank-local CUDA-event duration; its process median is the timing observation. Three independent screen process medians per candidate select the lowest mean. Those screens are excluded from 12 fresh counterbalanced process pairs. Pairs are the uncertainty units; all valid observations are retained. This measures a complete fixed prefill/decode invocation, not one layer. A positive first interval must replicate on a separate allocation using exactly the same libraries.

## Screening

| Process | Median invocation (ms) |
|---|---:|
| compile-control | 144.293 |
| compile-parent | 142.896 |
| compile-reference | 144.878 |
| compile-stable | 143.587 |
| compile-stream | 146.163 |
| mechanism-1-control | 144.201 |
| mechanism-2-stable | 142.375 |
| mechanism-3-stream | 146.286 |
| mechanism-4-stream | 146.689 |
| mechanism-5-stable | 142.449 |
| mechanism-6-control | 144.335 |

## Assigned SM-profiler measurements

Three separate instrumented captures follow 10 warmups per arm. The assigned profiler is unchanged. Each category is aggregate recorded milliseconds divided by 100 workers, averaged over four ranks. These concurrent categories are not serial recoverable latency. Mode 2 queue/load includes root admission and batch preparation in addition to descriptor staging; it is not pure queue dwell.

| Arm | Compute | Comm | Poll | Barrier | Queue/admission | Signaling issue | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| profile-reference | 47.999 | 18.544 | 91.538 | 1.498 | 1.617 | 4.452 | 12.584 |
| profile-stable | 47.988 | 18.387 | 91.460 | 1.494 | 1.614 | 4.466 | 12.563 |
| profile-candidate | 47.990 | 18.142 | 90.270 | 1.494 | 1.593 | 4.466 | 12.557 |

![Worker phases](worker-phase-accounting.png)

![Worker timelines](worker-timelines.png)

Each panel uses its own rank-local first actor; GPU clocks are not aligned. Green is inside the task timer, not proof of full arithmetic utilization. The selected candidate and stable queue control have the same task ownership. The rotating incumbent can differ: this is why the stable control is retained. Instrumented captures change runtime and cannot explain bare speedups by direct subtraction.

| Rank | Rotating-to-stable ordinary ownership differences across 17 passes |
|---|---:|
| 0 | 30,300 |
| 1 | 30,300 |
| 2 | 30,300 |
| 3 | 30,300 |

| Arm | Mean actor span | Mean work/P | Mean gap |
|---|---:|---:|---:|
| profile-reference | 178.232 | 66.543 | 111.689 |
| profile-stable | 177.972 | 66.375 | 111.597 |
| profile-candidate | 176.512 | 66.132 | 110.380 |

Work/P uses measured compute plus communication task durations divided by 100. The gap includes dependencies and runtime/profiler effects; it is not pure scheduler overhead.

| Arm | Data-chain bound | Data + fixed-worker-order bound | Maximum actor span |
|---|---:|---:|---:|
| profile-candidate | 129.442 | 139.008 | 176.521 |
| profile-reference | 130.145 | 140.708 | 178.238 |
| profile-stable | 130.031 | 140.544 | 177.975 |

Each bound holds its capture's measured task durations fixed, with transport, signaling and dispatch relaxed to zero. These bounds are not predictions of uninstrumented latency.

## What can be concluded

The fresh paired timings decide whether the selected implementation improves this workload. A direct-stream win over the rotating incumbent alone would combine assignment and delivery effects. The stable queue control helps separate them, but its screening timing is not a separate fresh paired causal comparison. Queue/admission ranges include different control work in mode 2. Static instruction/stack reductions establish generated-code changes, not an instruction-cache or memory-traffic cause. Do not claim a clean hardware-cause breakdown from these captures.

## Validation, artifacts and limits

Generated tokens, event counters, partial argmax, attention/MLP reductions and selected active-row tensor prefixes match the tested FIFO reference. Actual compiled-mode witnesses are checked every trial. Exact graphs match, all 17 epochs map to expected task sequences, and stable-control/candidate ownership matches. Task identities are reconstructed from the frozen deterministic policy, BEGIN markers and task-type order; the CSV does not directly record task IDs. This is agreement on one fixed workload, not independent full-model correctness or general speedup.

Assigned `leepoly/sm-profiler` commit `71fb1c1629ded75ada34422951f264aa2f3a0832` is unchanged. Source and executed-driver hashes are frozen in `source-sha256.json`; exact source is in `executed-source-overlay.tar.gz`, with `code-changes.patch` against parent34. `executed-driver.sh`, per-case configurations and run.log retain the actual commands. Raw SM CSV and tensor snapshots remain on Perlmutter; the ZIP contains compact evidence.

Remote: `/pscratch/sd/r/rb895/team24-mpk/runs/static-streams-20261125-48`.

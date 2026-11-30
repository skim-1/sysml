# MPK runtime hill climb: runtime-mechanism-20261124

Allocation **61925930**, four A100s, node `nid001025`. All 3,596 rank/trial correctness records pass.

**compile-prefetch4**: previous-best median **154.351 ms**, candidate **154.604 ms** (0.16% higher median latency). Mean paired benefit **-0.068 ms**, descriptive 95% t interval **[-0.554, 0.418] ms**.

The candidate does not establish an improvement over the previous best under the predeclared positive-interval rule. Retain the previous best.

![Fresh confirmation](fresh-confirmation.png)

## What stayed fixed

Dense Qwen3-8B; tensor parallelism across four A100s; batch 1; 115 formatted prompt tokens; three generated tokens; 17 graph passes. Raw prompt: `"Explain how a GPU executes tasks. " * 12`. Each GPU has 100 worker blocks and eight scheduler blocks. Two alternating receive buffers, the local-reduction guard and 100 LM-head partitions remain fixed. No attention, tensor math, tiles, data graph or FIFO ordering was changed.

## How the comparison works

The previous best is selected using completed earlier experiments. Screening chooses a candidate; its screening timings are excluded from confirmation. Confirmation uses six fresh counterbalanced process pairs, ten warmups and 30 measured invocations per process. Each invocation is summarized by the maximum rank-local CUDA-event duration. Six process pairs are the uncertainty units. This measures the fixed prefill/decode invocation, not one transformer layer.

| Pair | Previous best (ms) | Candidate (ms) | Benefit (ms) |
|---:|---:|---:|---:|
| 1 | 154.292 | 154.560 | -0.268 |
| 2 | 154.334 | 153.540 | 0.795 |
| 3 | 154.245 | 154.736 | -0.491 |
| 4 | 154.368 | 154.294 | 0.074 |
| 5 | 154.475 | 154.648 | -0.173 |
| 6 | 154.421 | 154.767 | -0.346 |

## Controls and screening

| Case | Screening process median (ms) |
|---|---:|
| compile-bestzero | 153.337 |
| compile-identity | 154.193 |
| compile-prefetch20 | 153.995 |
| compile-prefetch4 | 153.804 |
| compile-prefetch8 | 159.997 |
| compile-prune | 155.750 |
| compile-reference | 155.270 |

These screen/process values are descriptive and were used for candidate selection. They do not establish an independent speedup for every control. Source and compiled-configuration witnesses distinguish the controls from accidentally reusing a cached library.

The rebuild control retains the prior zero-lending path at cap 16. The pruning control removes the unreachable lending entry while retaining allocations, prepare synchronization and epoch publication. The prefetch controls change only the maximum number of task descriptors loaded together: 4, 8 or 20 instead of 16.

## Where the earlier gain occurs

Nsight Systems captures the unchanged cached original FIFO, synchronization-only and zero-lending binaries. Three fresh processes per arm contain three captured invocations each. For additive accounting, all components of one invocation use the same rank that has the largest CUDA-event duration.

| Nsight arm | Event interval | Persistent kernel | Prepare kernel | Residual |
|---|---:|---:|---:|---:|
| fifo | 155.0747 | 154.6558 | 0.0031 | 0.4158 |
| sync | 155.0369 | 154.6461 | 0.0032 | 0.3876 |
| zero | 154.2613 | 153.9800 | 0.0031 | 0.2782 |

Across the three blocks, FIFO-minus-zero event benefit averages 0.8134 ms: 0.6758 ms in persistent-kernel duration, -0.0001 ms in prepare duration and 0.1377 ms in the residual. Positive means zero-lending was faster. These instrumented observations locate the difference but do not by themselves identify an executed instruction, spill or cache mechanism.

The residual can include host/launch gaps and other device work. It is not a direct scheduler-overhead measurement. CPU synchronization API durations overlap GPU execution and must not be added as separate costs. Rank-local durations are compared; absolute GPU clocks are not aligned.

![Nsight mechanism controls](nsight-mechanism.png)

## Assigned SM profiler

One separate fully instrumented invocation per arm follows ten warmups. Profile allocation: 61927876, node nid001224. Each case uses the unchanged assigned `leepoly/sm-profiler`. Full tracing perturbs runtime; these values must not be subtracted from the bare latency.

| Instrumented arm | Compute | Communication | Poll | Barrier | Queue/load | Signaling | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous best | 56.613 | 18.189 | 92.717 | 1.497 | 1.657 | 4.457 | 12.573 |
| compile-prefetch4 | 56.482 | 17.470 | 91.947 | 1.497 | 3.139 | 4.461 | 12.924 |

Values are recorded ms per worker, averaged over four ranks. Polling includes necessary producer waits as well as detection delay. Concurrent waits are not additive serial savings. Green task timing does not mean every arithmetic unit is busy.

![Assigned profiler phase accounting](worker-phase-accounting.png)

![Assigned-profiler worker timelines](worker-timelines.png)

Each row is one worker block. Timelines sample at 50 µs using each rank’s own first actor as its origin; GPU clocks are not cross-aligned. Short events can disappear in this view. Exact raw CSV files and tensor snapshots remain in the remote run directories identified in the provenance manifest.

The selected prefetch control records 3.139 ms per worker in queue/load versus 1.657 ms for the parent. Compute records 56.482 versus 56.613 ms. A smaller descriptor batch can require more refills; these measurements show the resulting tradeoff rather than an automatic reduction in overhead. Queue/load includes waiting for enqueued work and is not pure bookkeeping. These concurrent worker differences are not serial wall-time savings.

## Work-conserving lower bound and gap

For one GPU, T_work = sum of measured compute/communication task durations divided by 100 workers. This relaxes dependencies and dispatch costs. The actor-span minus T_work gap therefore contains necessary dependency stalls as well as runtime effects; it is not a pure scheduler-overhead measurement.

| Instrumented arm | Mean rank actor span (ms) | Mean rank work/P (ms) | Mean rank gap (ms) |
|---|---:|---:|---:|
| profile-reference | 187.703 | 74.802 | 112.901 |
| profile-candidate | 187.922 | 73.952 | 113.969 |

Each value averages the four independently measured rank-local quantities. The critical-chain bounds below use the dependency graph across ranks and measured task durations, without aligning GPU clock origins.

| Instrumented arm | Data-chain bound | Data + FIFO-chain bound | Maximum rank actor span |
|---|---:|---:|---:|
| profile-candidate | 139.473 | 148.684 | 187.925 |
| profile-reference | 140.452 | 150.247 | 187.707 |

Bounds use each capture’s own measured task durations and relax dispatch, signaling and transport costs. A lower measured-duration bound with the same graph is not a shorter dependency structure or a promised speedup.

All four assigned-profiler rank captures reproduce the same task graph and worker assignment over all 17 passes.

The rebuild control has the same persistent-kernel static instruction stream as the earlier zero-lending library except for assertion source-line immediates. This supports its role as a build control; it does not establish identical runtime memory placement or traffic.

## Validation and limits

3,596 rank/trial records pass token, counter, partial-argmax, attention/MLP reduction and selected active-row tensor agreement with the tested FIFO reference. Exact task-graph and compiled configuration checks pass. All zero-lending role counters remain zero. This is agreement with FIFO, not an independent full-model reference proof.

One model, batch and prompt are tested. Each bare confirmation uses one allocation; SM captures may use a separate allocation, identified above. A positive result should be confirmed on another allocation and workload. A negative result rules out this tested implementation/configuration, not every possible scheduling design. Both the parent and these controls retain FIFO task ordering; no dynamic reassignment or work stealing is being claimed.

## Reproduction and evidence

The per-study commands are saved in `executed-driver.sh`. Additional drivers and restarts are identified in `execution-context.json` and documented below. `run-followup.sh` in the runtime-mechanism cohort records the final allocation and runs its SM-profile pair followed by the queue/epoch/layout study. `case-config.json` and `run.log` in each remote case record the actual settings and output. `execution-context.json` identifies the allocation. `source-sha256.json` and `executed-source-overlay.tar.gz` identify the executed source, libraries, assigned profiler and raw traces.


Machine-readable results: `fresh-pairs.csv`, `screening-latency.csv`, `holdout-summary.json`, `correctness-analysis.json`, `runtime-config-validation.json` and, where collected, `nsight-invocations.csv` and `profile-accounting.json`.

## Launch-script correction

The first confirmation attempt was rejected by the compiled-cache guard before the candidate kernel launched: a shell variable holding the selected prefetch cap was overwritten by the reference case. Per-case variables were made local, the interrupted pair was excluded in full, and all six confirmation pairs restarted. Screening data and compiled kernels were unchanged. See `confirmation-restart.md` and `confirmation-driver.sh`; the original attempt is preserved remotely.

The original allocation ended when its idle owning shell auto-logged out. Bare timing and Nsight capture were already complete. Both SM-profile arms were rerun together on the profile allocation listed above; the incomplete profile comparison was archived and excluded.


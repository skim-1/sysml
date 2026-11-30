# Scheduler hill climb: completed earlier rounds

All experiments keep the attention and matrix-multiplication implementations unchanged. The workload is Qwen3-8B on four A100s, batch 1, a formatted 115-token prompt, three generated tokens, 100 logical workers and 17 graph passes. The prompt text is `"Explain how a GPU executes tasks. " * 12`.

Both reference and candidate use the local-producer readiness fix. Latency is the median of per-invocation maximum-rank CUDA-event times. These are whole invocation timings, including prompt processing; they are not single-task durations. Copies for final-tensor checks occur after timing. Different rounds are separate experiments and should not be pooled as a randomized comparison.

## 1. Scheduler counts and dynamic role lending

Job `61812739`: two warmups and 12 measured invocations per fresh process, one communication buffer.

| Configuration | Median ms | Numerical checks |
|---|---:|---|
| FIFO, 8 scheduler CTAs, initial control | 156.178 | Pass |
| Dynamic shared-state, 8 scheduler CTAs, 1 lender | 172.665 | **Fail: exclude timing** |
| Dynamic shared-state, 8 scheduler CTAs, 2 lenders | 172.120 | Pass |
| Dynamic shared-state, 8 scheduler CTAs, 4 lenders | 173.519 | Pass |
| FIFO, 4 scheduler CTAs | 156.128 | Pass |
| Dynamic shared-state, 4 scheduler CTAs, 1 lender | 188.029 | **Fail: exclude timing** |
| FIFO, 8 scheduler CTAs, final control | 155.033 | Pass |

The two invalid configurations produced the same output tokens but different intermediate/final tensors. Token agreement alone would have missed the failure. A dependency-graph check found missing ordering guarantees for reuse of the single receive buffer. These are missing guarantees, not counts of observed races. Alternating attention and MLP receive buffers adds 256 KiB per GPU on this workload and no extra send tasks or payload bytes. The one-lender configuration passed the later two-buffer test below. This supports the diagnosis without proving correctness for every possible graph.

The valid dynamic candidates were slower. Reducing static scheduler count from 8 to 4 did not establish a gain: its result lies between the two FIFO controls. This does not rule out every dynamic design; it rejects these implementations/configurations on this workload.

## 2. Queue publication and control routing

Job `61812906`: two warmups and 12 measured invocations per process, one communication buffer. All final numerical comparisons, reduction checks, counters, partial argmax and tokens passed.

| Configuration | Median ms |
|---|---:|
| Original FIFO publication, initial control | 155.822 |
| Coordinator-routed FIFO controls | 154.950 |
| Single-writer release store, publish each descriptor | 155.748 |
| Single-writer release store, publish batches of 4 | 155.231 |
| Single-writer release store, publish batches of 16 | 163.192 |
| Original FIFO publication, final control | 155.375 |

The release-store experiment exploits one scheduler writer per worker queue. It still publishes initialized descriptors with release ordering, immediately publishes control/termination tasks, and flushes partial batches. Producer completion counters remain atomic. Batch 16 was slower; small apparent advantages required confirmation. Coordinator control routing is a local routing experiment, **not a completed hierarchical scheduler across GPUs**.

## 3. Independent confirmation and stable task placement

Job `61814129`: two communication buffers throughout. Six screening processes used five warmups plus 12 measured invocations each. All passed numerical checks.

| Screening configuration | Median ms |
|---|---:|
| Original FIFO, 8 scheduler CTAs | 155.484 |
| Coordinator-routed FIFO | 156.333 |
| FIFO, queue publication batch 4 | 155.645 |
| Dynamic shared-state, 8 schedulers, 1 lender | 171.684 |
| Dynamic noinline worker, 12 schedulers, 4 lenders | 169.411 |
| FIFO with stable compute placement | 155.548 |

Stable placement preserves FIFO but stops the BEGIN control task from rotating the compute round-robin cursor between passes. It does not reorder task dependencies or change tensor tiling. Stable placement and batch-4 publication advanced to fresh-process confirmation, selected by screening medians. Selection samples are not confirmation evidence.

The holdout processes used 10 warmups plus 20 measured invocations each, interleaved as baseline / stable / batch-4 / batch-4 / stable / baseline / baseline / stable / batch-4 / baseline. One baseline process failed before GPU execution because its TCP rendezvous port was in use; it is excluded and its failure log is retained. The next round uses ports below the compute node's ephemeral-port range.

| Holdout configuration | Independent process medians, ms | Median of process medians |
|---|---|---:|
| Original FIFO | 156.248, 156.436, 155.172 | 156.248 |
| Stable placement | 155.335, 155.494, 156.392 | 155.494 |
| Publication batch 4 | 162.033, 155.486, 156.551 | 156.551 |

All completed holdouts passed the numerical checks. Stable placement was about 0.48% ahead by these medians, but the process ranges overlap. This is not a reliable speedup claim. Batch-4 publication was not retained as the reference for the next round. Stable placement was retained provisionally, with fresh original-FIFO controls in the next experiment.

## What the assigned profiler shows

The unmodified `leepoly/sm-profiler`, commit `71fb1c1629ded75ada34422951f264aa2f3a0832`, recorded one instrumented invocation each for original FIFO and stable placement. A marker separates the local-input check before reduction from its remote-input wait. The local marker is nested inside dependency polling and must not be added to it again.

| Four-rank mean, instrumented ms per worker unless stated | FIFO | Stable placement |
|---|---:|---:|
| Recorded actor span, wall ms | 220.516 | 219.904 |
| Compute + communication work / 100 workers | 79.117 | 78.301 |
| Span minus work-only bound | 141.399 | 141.603 |
| Dependency polling | 118.096 | 118.918 |
| Of polling: local reduction-input guard | 1.119 | 1.087 |
| Of polling: remote reduction-input wait | 6.590 | 8.298 |
| Of polling: other local dependencies | 110.387 | 109.532 |
| Block barrier | 1.738 | 1.695 |
| Completion signaling | 5.181 | 5.050 |
| Queue/load | 1.852 | 1.830 |

Most recorded polling is for local producer dependencies in these traces; it is not all network waiting. This table describes where worker time goes, not which time can be recovered. A scheduler cannot execute a consumer before its inputs exist. Dispatch activity overlaps workers and cannot be added to worker time as another serial cost.

The local dependency-chain analysis maps 509,082 compute/communication tasks per rank, checks task types against FIFO replay, and verifies 509,065 local producer/consumer execution-order relationships per rank. The chain bounds for original FIFO are 137.740, 141.963, 140.047 and 146.709 ms, versus work-only bounds of about 78–81 ms. Remote dependencies are relaxed, so these are incomplete but stronger lower bounds. They use measured instrumented durations and do not predict uninstrumented runtime or speedup.

![Work and local-chain bounds](earlier-local-chain-bounds.png)

Green is total timed task work divided by 100 workers. Blue raises that lower bound to account for local tasks that must run in order. Yellow is the span above the stronger bound; it still includes remote dependencies, synchronization, runtime work and instrumentation. Yellow is **not established avoidable scheduler overhead**.

## Reproducibility

Each round's local directory contains the exact submitted script, analysis scripts, JSON summaries and a compact evidence archive with raw rank trial records and process logs:

- `../scheduler-hillclimb-20261122/`: job `61812739`, `run-screen.sh`, receive-buffer ordering check.
- `../queue-publication-20261122/`: job `61812906`, `run-publish.sh`, single-writer publication patch and CPU protocol checks.
- `../scheduler-confirmation-20261122/`: job `61814129`, `run-confirm.sh`, placement patch, profiler accounting and local-chain analysis.

Full compiled graphs, generated CUDA, profiler CSV/JSON and final-tensor snapshots remain in the corresponding `/pscratch/sd/r/rb895/team24-mpk/runs/…-14`, `…-15` and `…-16` directories. Compact local archives intentionally omit the multi-gigabyte raw traces and snapshots. Their JSON trial records retain the original remote snapshot paths.

The `all-measured-invocations.csv` file collects timings from the retained raw trial records. It includes invalid screens for transparency; consult the correctness results before comparing a configuration. Four rank times from one invocation are not four independent experimental samples.

# Which producers hold up the four-GPU run?

We analyzed the existing baseline FIFO traces for Qwen3-8B with **115 input tokens, batch 1, three generated tokens, and four A100s**. There are five paired invocations, each with four rank traces. This analysis did not run the slower experimental scheduler or allocate GPUs.

**The strongest current compute candidate is attention.** We also identified MLP projections and the LM head on a global dependency-chain model. Some send tasks are stalled before communication even begins because their producing GEMM is still running.

The first two questions can be answered for concrete local dependencies. The third now has a cross-GPU dependency model, but the exact observed end-to-end critical path remains unresolved. We distinguish these explicitly below.

## 1. Which producer is the consumer waiting for?

Tasks carry dependency-event IDs and completion-event IDs. We match a consumer's dependency event to every task that triggers it. Remote event IDs encode the destination GPU, so a send on GPU 0 can be matched to a reduction's dependency event on GPU 1.

All producer-group counts across the four graphs match the runtime's expected trigger counts. The graph contains 29,938 non-control tasks per GPU per pass and **878,240 producer–consumer edges across four GPUs per pass**. Each invocation has 17 graph passes.

Task identities come from the previously validated deterministic FIFO replay: every worker's task count/type and local dependency ordering were checked against the captured source and trace. The assigned SM profiler did not record task IDs directly. This replay applies to the captured FIFO baseline, not the reordered experimental policy.

For local blocked consumers, we select the producer with the latest recorded signaling-start as a concrete unfinished-input witness. It is known not to have entered signaling during the conservative unfinished interval. It is not necessarily the last release at an exact instant, because the atomic release lies inside a signaling range.

### Exact examples from the actual traces

| Producer | Waiting consumer | Producer execution overlapping that consumer's poll | Model-chain status |
| --- | --- | ---: | --- |
| GPU 0, trial 4, pass 13: attention task **861**, layer 1, worker 91 | Attention-output projection **863**, worker 93 | **93.088 µs** | 1.824 µs slack in the relaxed model |
| GPU 0, trial 5, pass 16: MLP down-projection **509**, layer 0, worker 27 | Send **573**, worker 91 | **23.296 µs** | Zero slack in the relaxed model |
| GPU 1, trial 5, pass 1: QKV projection **20**, layer 0, worker 18 | Attention **35**, worker 33 | **20.960 µs** | 0.128 µs slack in the relaxed model |
| GPU 0, trial 5, pass 5: LM-head tile **29778**, worker 16 | Partial argmax **29874**, worker 16 | **0 µs** | Zero slack in the relaxed model |

The LM-head tile itself runs for **894.880 µs**. Its consumer starts polling afterward, so there is no overlapping consumer wait in that example. This is why ranking kernels only by accumulated dependency waits would miss important computation.

For the attention example, a group of 64 local projection tasks requires the attention outputs. For the MLP example, send 573 is **not transferring data during the highlighted wait**: it is waiting for down-projection 509 to produce that data. Faster network transfer would not directly remove that compute interval.

![Actual local producer–consumer intervals](producer-consumer-examples.png)

Both rows in each example use the same GPU clock. Purple is the producer's completion-signaling envelope, not an exact release timestamp. The model-chain status is explained in question 3; it is not proof of observed global criticality.

### Following the MLP example across GPUs

Send 573 on GPU 0 contributes to **reduction 765 on GPU 1**. That reduction also requires send 574 from GPU 2 and send 574 from GPU 3. The graph establishes these exact edges:

```mermaid
flowchart LR
    A["GPU 0: down projection 509"] --> B["GPU 0: send 573"]
    C["GPU 2: down projection 509"] --> D["GPU 2: send 574"]
    E["GPU 3: down projection 509"] --> F["GPU 3: send 574"]
    B --> G["GPU 1: local reduction 765"]
    D --> G
    F --> G
```

We know why GPU 0's send was waiting during the 23.296 µs example. We do not know which of the three sends arrived last at GPU 1 from the existing timestamps. Naming a required producer and proving that it is the final remote gate are separate claims.

## 2. Was the producer queued, computing, or communicating?

We partition each selected local producer's overlap with a blocked consumer by producer execution start, execution end, and signaling-start. We then inspect that producer's own dependency bounds when available.

Values below are **normalized consumer-worker time**: sum consumer polling intervals, divide by 96 workers on each rank, and average ranks and trials. They are not end-to-end elapsed time. Concurrent waiting consumers count separately.

| Selected producer's state during the consumer's local wait | Mean ms/worker |
| --- | ---: |
| Its own inputs definitely unfinished; producer has not started | **34.213** |
| Its own local input-release time lies inside the uncertainty envelope | 2.266 |
| Inputs definitely ready, but producer not yet executing | **4.347** |
| Producer not started; its own remote readiness unresolved | 0.545 |
| Producer executing its task | **39.964** |
| Producer execution ended, but signaling has not started | 1.126 |
| Total attributed local unfinished-input polling | **82.460** |

![Producer-state accounting](producer-state-breakdown.png)

The earlier broad “producer not started” category was 41.370 ms/worker. Of that, **34.213 ms** happened while its own inputs were definitely unfinished. “Unstarted” therefore cannot be treated as “a ready task stuck in a queue.” That producer may be held up by computation or communication further upstream.

Even the 4.347 ms ready-but-not-executing category is not pure queue dwell. It includes worker assignment, the producer's own dependency check, block barrier and runtime/profiler transitions. Only 0.565 ms/worker of this selected-producer consumer overlap precedes the producer's own polling phase. We lack per-task enqueue timestamps.

While selected producers were executing, attention accounts for **29.738 of the 39.964 ms/worker** of overlapping consumer waits. This is a concrete reason to investigate attention computation rather than repeatedly search for different ready work.

### Communication distinctions

Send task 301 contains put operations, `nvshmem_quiet`, and a remote signal operation. Local-reduction task 107 contains both `nvshmem_quiet` and arithmetic. Those timers cannot isolate wire transfer, quiet waiting, or signal delivery.

For remote dependencies, we can name the required sender tasks from event IDs, but we cannot identify the last arriving sender precisely from unaligned GPU timestamps. Direct remote polling is also not the complete communication penalty: communication can delay a reduction, which delays a local norm, which causes many later local consumers to wait.

## 3. Is the producer on the chain that determines total runtime?

### What we can establish now

We built a **global fixed-duration dependency model** that includes local and remote edges. Unlike the earlier rank-local chain calculation, it follows dependencies between GPUs. It also includes each rank's graph-end dependency before that rank's next pass; it does not invent a global barrier between passes.

Each non-send node uses its measured execution duration. Send nodes have zero duration because the old trace does not timestamp remote signal delivery; using their entire task duration as a prerequisite could impose an unsupported ordering. Local reductions retain their measured duration, including quiet. Scheduling/resource delays and most release overhead are omitted.

This gives a relaxed lower bound **conditional on the measured task durations staying fixed**. It needs durations and dependency IDs, so it does not subtract timestamps across GPU clocks.

Across five trials the longest model chain is **132.113 ms on average** (132.088–132.157 ms). The maximum individual rank actor spans are around 189 ms. That difference is not a recoverable scheduler budget: communication and resource constraints were deliberately relaxed, and instrumentation remains present.

| Stage on the selected longest model chain | Mean measured duration on that chain, ms |
| --- | ---: |
| Attention kernels | **45.012** |
| MLP gate/up projection | **24.027** |
| LM head | **15.130** |
| MLP down projection | 12.786 |
| QKV projection | 10.942 |
| Local reductions, including quiet | 10.331 |
| RMS normalization | 5.449 |
| Attention output projection | 5.142 |
| Other stages | 3.294 |

These values cover all 17 passes, not one layer. Stages can appear on the chain on different GPUs.

![Global dependency-chain ranking](global-compute-chain.png)

A task's **model slack** is how much shorter its longest through-task path is than the model's overall longest path. Zero means the task lies on a longest path in this model. The attention example is within 1.824 µs of it; the down-projection and LM-head examples have zero model slack.

We validated every selected path edge and weight sum, checked iteration transitions, and checked the forward/backward model against an independent small cross-rank, two-pass DAG. Five paths and all checks passed.

### What we have not established

This is **not a reconstruction of the exact observed end-to-end critical path**. A real bottleneck might be a send/quiet interval or a scheduling/resource dependency that this relaxed model omits. A producer that lies on the relaxed chain is a candidate, not a proven runtime limiter.

To resolve the remaining ambiguity, the next profiling extension should record:

1. Per-task enqueue/dequeue and readiness observations, with task IDs, to separate queue residence from dependency checks and barriers.
2. Internal put, quiet and signal-issue intervals, plus equivalent quiet markers in local reductions.
3. Receiver-side arrival evidence or bounded cross-GPU clock correlation, to follow remote releases without assuming GPU clocks are synchronized.

That instrumentation should be evaluated for perturbation and compared against uninstrumented latency. No additional GPU run was necessary to establish the compute-limited examples above. Exact remote critical-path attribution still needs those measurements.

## What computation would we investigate first?

**Attention is the strongest current kernel candidate.** It produces the largest measured overlap with consumer waits and the largest contribution to the relaxed chain. The captured four-GPU graph has only two attention tasks per layer on each GPU. Extra workers cannot join an already executing task. Kernel improvement or finer task decomposition could help, but splitting attention also adds reduction and scheduling costs; no benefit has been measured.

**MLP gate/up projection is the second major compute candidate.** Its small recorded consumer-wait overlap does not make it unimportant: workers can be occupied doing the projection instead of already polling as consumers.

**The LM head presents a more specific possible elimination opportunity.** The captured demo appends final norm, LM head and argmax to every graph pass. The offline batch-finalization code copies output tokens into the sequence only when `step + j + 1 >= prompt_len`. For batch-one greedy inference with 115 prompt tokens and an eight-token chunk, the first 14 prefill passes do not need emitted next-token outputs. Their LM-head results therefore appear unused for this workload. The LM head still lies before the graph-end event that advances the next pass.

A concrete next implementation experiment is to skip LM-head/sampling computation on passes whose outputs are unused, while preserving completion events and the prompt-boundary/decode passes. This requires correctness testing; it has not been implemented or benchmarked. The 15.130 ms chain contribution is not a promised gain, and mixed batches or other decoding modes need their own handling.

Compute optimization and task decomposition are distinct from changing scheduling policy. These are additional evidence-driven experiments; they should not be presented as an implemented replacement scheduler.

## Optional model sensitivity, not speedup predictions

Uniformly reducing every task duration in a stage by 10%, while holding all other measured durations fixed, changes the relaxed model chain by:

| Stage changed | Mean reduction in model-chain length, ms |
| --- | ---: |
| Attention | 4.500 |
| MLP gate/up projection | 2.402 |
| LM head | 1.513 |
| MLP down projection | 1.277 |
| QKV projection | 1.094 |
| Attention output projection | 0.514 |

This ranks conditional sensitivity. It does not establish that such a kernel improvement exists or would translate into those end-to-end latency gains.

## Reproduction and provenance

Original evidence: `../multigpu-20261108/multigpu-20261108-01-evidence.tar.gz`, SHA-256 `712344504f67b4db0273077757aa75773ca070cb4d0f673c99dbae127446f4eb`.

Inputs: `../trace-attribution-20261109/graphs/four-long-task_graph_[0-3].json`, the 20 matching `4g-long-rR-tT-mapped.npz` arrays, and the previously validated per-trace JSON totals. Mapped columns are compute start/end, poll start/end, signaling start/end, barrier start/end, worker ID and event number. Graph passes and task IDs are zero-indexed inside NumPy arrays; report examples use one-based pass numbers.

```bash
work/plot-env/bin/python outputs/producer-chain-20261116/analyze-producer-chains.py
work/plot-env/bin/python outputs/producer-chain-20261116/validate-and-select.py
work/plot-env/bin/python outputs/producer-chain-20261116/plot-findings.py
```

Main outputs: `producer-chain-analysis.json`, `producer-stage-summary.csv`, five `trial-N-relaxed-chain.json` files, `selected-examples.json`, `validation.json`, and the three figures. The compact evidence ZIP includes these results and scripts; original raw traces and mapped arrays remain in the source evidence directories rather than being duplicated.

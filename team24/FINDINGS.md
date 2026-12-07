# Consolidated MPK findings

*Updated December 6, 2026 with the December 3–6 study. Ravnoor Bedi's November 30 consolidation is preserved below; additions are marked "Dec 3–6".*

**Two FIFO-preserving results are supported by paired confirmation experiments: the zero-lending runtime (−1.6%, now reproduced on three nodes) and coarser all-reduce communication tasks (−6.8% to −7.1% on two nodes, −7.95% when combined with zero-lending). Neither changes the scheduling policy. No alternative scheduling policy has beaten FIFO, including the newly implemented work stealing, hierarchical stealing, low-overhead targeted stealing and early next-pass dispatch. Per-task traces show why: on one GPU the critical path covers the whole invocation and is 96.9% task compute, and dependency handoffs cost about 1 µs each.**

## The improvements we actually measured

For Qwen3-8B, batch 1, 115 formatted prompt tokens, three generated tokens and four A100s:

### Zero-lending runtime (November 23)

| Configuration | Median of six process medians |
|---|---:|
| Original FIFO implementation | 156.333 ms |
| FIFO-preserving zero-lending runtime | 153.814 ms |

That is **1.61% lower median latency**, or a 1.0164× ratio. The mean paired benefit is **2.162 ms**, with descriptive 95% t interval **[0.840, 3.484] ms**. All six fresh pairs favor the candidate. Each process has ten warmups and thirty measured invocations; each invocation uses the maximum rank-local CUDA-event duration across four GPUs. The process pairs are the statistical units.

These numbers were independently recomputed from the saved per-rank trial JSON files during this consolidation. All 2,328 saved rank-trial numerical checks were inspected, including agreement of the selected active-row tensors with FIFO. This is a fixed prefill/decode invocation measurement, not a single-layer measurement or an independent complete-model reference proof.

**Dec 3–6 reproductions** (same workload, settings and timing; rebuilt environment, see "Environment changes"):

| Node / design | FIFO | Zero-lending | Paired benefit (95% CI) |
|---|---:|---:|---|
| 40 GB node, 3 pairs (job 62574941) | 155.41 ms | 152.71 ms (−1.74%) | +2.52 ms [+1.17, +3.86] |
| 80 GB node, 3 rotated rounds (job 62560345) | 144.85 ms | 142.51 ms (−1.62%) | 3/3 rounds faster |
| 40 GB node, 6 pairs (job 62782954) | 155.05 ms | 153.35 ms (−1.10%) | +1.69 ms [+1.10, +2.27], 6/6 pairs |

### All-reduce communication granularity (Dec 3–6)

Each per-layer all-reduce is split into `hidden_size // 64` = 64 tasks by default. Setting `MPK_ALLREDUCE_TASKS=32` (128-column tiles) halves the number of send and reduce tasks. FIFO runtime, same workload and settings, 10 warmups and 30 measured invocations per process:

| Experiment | FIFO, 64 tasks | 32 tasks | Paired benefit (95% CI) |
|---|---:|---:|---|
| Sweep, node nid001185, 3 rotated rounds | 155.39 ms | 144.31 ms (−7.13%) | +11.13 ms [+10.76, +11.51] |
| Confirmation, node nid001032, 6 pairs | 155.05 ms | 144.50 ms (−6.80%) | +10.67 ms [+10.14, +11.20], 6/6 pairs |
| **Combined with zero-lending**, same 6 pairs | 155.05 ms | **142.73 ms (−7.95%)** | **+12.20 ms [+11.51, +12.89]**, 6/6 pairs |

In the sweep, 16 tasks measured −6.95% and 8 tasks −2.80%: too few tasks leave workers idle. Zero-lending adds +1.53 ms [+0.93, +2.13] on top of 32 tasks, so the two effects are additive. **All 96 saved snapshot tensors are byte-identical** between 64 and 32 tasks (4 ranks × 2 trials × 12 tensors, including final all-reduce, attention and MLP outputs, RMSNorm and argmax partials); only the event-counter buffers differ, because the graphs have different events. All processes produced tokens `[151667, 198, 32313]`.

This is a **task-granularity** result, not a scheduling policy: FIFO order and assignment rules are unchanged; the task graph has 20,732 instead of 29,948 tasks per GPU per pass. The send and reduce kernels are unchanged (they take their tile width from the task graph). It required generalizing the local-readiness check (below).

## How we found them

**Zero-lending runtime.** While investigating dynamic scheduler-to-compute lending, we created a control with **zero borrowed blocks**. It retained an alternative compiled worker-entry path, explicit worker state, preparation synchronization and runtime bookkeeping, but restored original FIFO control-event routing.

Both configurations have **100 workers, eight scheduler blocks, the same task graph and the same per-worker FIFO task order**. Full traces checked identical worker assignments across all seventeen graph passes. Role counters are zero: no block switches between scheduling and computation in the winning configuration. Attention/GEMM implementations and task tiles are unchanged in this comparison.

We know which configuration was faster. **We have not isolated the internal cause.** Code generation, runtime memory layout and execution timing all differ. We must not attribute this gain to work stealing, producer priority, readiness bitmaps or dynamic reassignment. “Split” here describes the worker-entry implementation, not two separately launched MoE stages.

*Dec 3–6:* the cause is still not a scheduling mechanism. Assigned-profiler traces (80 GB node) put the whole gain in dependency polling (−2.44 ms per worker), with compute, barrier, signaling and queue time unchanged. Per-task handoff traces show identical local handoff components, identical signaling time per task type and identical remote (NVSHMEM) wait (1.30 vs 1.33 ms per worker over 313,344 tasks). With that lightweight trace enabled the two runtimes measure within 0.2 ms (156.34 vs 156.15 ms), while untraced runs on the same node differ by 2.46 ms. A few extra stores per task remove the gain, which points to a code-generation or timing side effect rather than a better scheduling decision. Zero-lending's compiled kernel is also larger, not smaller (21,288 vs 11,080 static instructions, 896 vs 368 stack bytes; `fifo-identity-20261123/compiler-resource-audit.json`).

**All-reduce granularity (Dec 3–6).** A critical-path decomposition of a traced four-GPU invocation put send tasks at 19.6 ms of the 156 ms critical path (12.5%). Each send moves a 1 KB tile (8 tokens × 64 columns × 2 bytes) to one peer and costs about 8 µs, almost all fixed latency (one put per token row, `nvshmem_quiet`, remote signal). Each worker ran about 138 sends per pass; the three sends of a tile were already on three different workers, so placement was not the limit. Fewer, larger sends pay that fixed latency, and the worker loop's ~1.8 µs per-task overhead, half as often.

## Strength and limits of those results

**Zero-lending.** The candidate was selected using an earlier three-pair experiment whose interval included zero. The six confirmation pairs were collected separately, in a new allocation, with counterbalanced order; the earlier screening observations were excluded. Thus the effect direction appeared in two allocations, and one fresh confirmation interval was positive.

This is meaningful evidence for a small improvement on the tested workload. It **does not meet the later, stricter standard of two positive twelve-pair confirmation experiments**, and it does not establish a general speedup across models, batches or GPU counts. Calling it a supported workload-specific implementation result is more accurate than claiming a new scheduling algorithm won. *Dec 3–6:* the direction has now appeared on three more nodes with positive intervals on two of them.

The detailed measurements and source records are in [the confirmation report](experiments/zero-split-confirmation-20261123/README.md), [raw paired results](experiments/zero-split-confirmation-20261123/process-results.csv), and [the earlier identity controls](experiments/fifo-identity-20261123/README.md).

**All-reduce granularity (Dec 3–6).** Two nodes (3 rounds, then 6 pairs), all pairs favorable, byte-identical tensors. Limits: one workload (Qwen3-8B, batch 1, four GPUs; one GPU has no all-reduce); larger batches send more rows per tile, so the best granularity may shift. Its scope is task granularity rather than scheduling policy, which belongs under the brief's granularity question, not as the new scheduler.

## What else we learned

| Work | Defensible finding |
|---|---|
| Ready-first, producer-priority and published local bitmap prototypes | Implemented and tested. Their reported pilots were slower; they did not establish a successful replacement for FIFO. Older token-only validation is weaker than the later tensor checks. *Dec 3–6:* the published bitmap measured +34.0% on 4 GPUs and +10.2% on 1 GPU (80 GB node, 3 rounds). |
| Static critical-path priority | Reordering could put an incoming reduction wait ahead of an outgoing send needed by another GPU. A dependency-only priority score missed ordering constraints imposed by worker queues. The tested policy regressed. |
| Dynamic scheduler lending | Implemented. Re-entry-state and missing local-producer readiness problems were investigated and repaired. Corrected lending variants remained slower in the reported comparisons. Incorrect runs are diagnostic evidence, not performance baselines. *Dec 3–6:* unified lending with 4 blocks measured +12.3% (80 GB node, 3 rounds). |
| Hierarchical prototype | A coarse GPU-0 graph-pass admission coordinator was implemented. *Dec 3–6:* now timed. It is neutral: −0.34%, paired +0.23 ms [−1.32, +1.79] (40 GB, 3 pairs); −0.43% on the 80 GB node. It adds one cross-GPU barrier per pass and changes nothing else. |
| Static worker/scheduler allocation | A 106-worker/two-scheduler candidate looked promising. Eight-pair confirmation gave +0.785 ms with interval [−0.283,+1.853] ms, so no reliable gain was established. |
| Cross-worker stealing | *Dec 3–6: implemented and benchmarked* (`work_stealing.cuh`, `MPK_RUNTIME_POLICY=steal`/`steal_group`/`hierarchical_steal`). A worker whose queue head is not ready lets warp 0 scan other workers' queues for a ready task of a whitelisted compute type and claims it with one `atomicMax` on a per-task iteration word; owners claim the same way and skip stolen tasks. Correct on every run (tokens; stolen count equals owner-skipped count, about 460,000 per invocation on 4 GPUs). Slower: flat +17.3% (−27.3 ms [−29.6, −25.0]), group-first +19.6%, group-first plus the GPU-0 coordinator +20.0% (40 GB, 3 pairs each); +14.2% and +19.3% on 1 GPU. |
| Low-overhead targeted stealing (Dec 3–6) | `steal_targeted`: SiLU tasks only (the only type that passed the November stealing screen), scan only after a ~2 µs wait, exponential backoff, at most one steal per blocked head, counters in registers. +8.5% (40 GB, 3 rounds; about 10,000 steals per invocation). Ablations: nothing stealable +6.2% (the fixed cost of the decision path on every task); every type stealable with the same mechanisms +17.8%. The type restriction, not the threshold/backoff, removes most of the cost; the remaining slowdown is fixed overhead. |
| Weight prefetch while waiting (Dec 3–6) | Branch `team24/weight-prefetch`: L2-prefetch each GEMM task's weight slice before its dependency poll. 128 KB per task: −0.88%, +1.34 ms [−1.12, +3.81] (not established). 512 KB: +4.1% on 4 GPUs (−6.38 ms [−9.79, −2.97]) and +12.9% on 1 GPU, consistent with overflowing the 40 MB L2. A runtime mechanism, not a scheduling policy. |
| Early next-pass dispatch (Dec 3–6) | Branch `team24/early-dispatch`, `MPK_EARLY_DISPATCH=1`: publish each graph pass one pass ahead; root tasks wait on the launch event, which the scheduler bumps after `prepare_next_batch`; the already-published pass is cancelled at termination. Correct (104 of 104 snapshot tensors byte-identical, clean termination on 1 and 4 GPUs). Slower: 157.08 vs 155.01 ms (+1.33%), paired −2.01 ms [−2.47, −1.55], 6/6 pairs (job 62784152). It removes the ≈52 µs gap at each of 16 pass boundaries (≈0.85 ms) but costs more; a plausible, unmeasured cause is the schedulers publishing ~30K queue entries during a running pass instead of between passes. |
| Cross-pass pipelining (Dec 3–6) | Not implemented: passes share activation buffers, per-pass metadata and fixed task pointers, so overlap needs duplicated buffers, metadata and graphs plus new cross-pass dependencies. A trace-driven list-scheduling bound (1 GPU, validated at 249.2 ms simulated vs 250.0 ms measured) gives at most 31% (172.0 ms), or about 24% if GEMM stages already at memory bandwidth cannot overlap. The only large policy-level ceiling found. |
| Polling, placement and coalescing | GPU-scope polling (−0.22%) and skipping the sleep after a successful check (−0.22%) were not established in November; a placement search over 84 candidates found 0 ms of modeled gain; the completion-coalescing audit found zero removable atomics. |
| Later runtime optimizations | Descriptor prefetching, queue specialization, cooperative dispatch, ring indexing, completion signaling, metadata, counter placement and counter width did not establish further gains over the selected incumbent in their completed comparisons. Some local metrics improved without improving invocation latency. |

The latest deferred-acquire experiment was **stopped during its planned confirmation at the user's request**. Its initial 1,760 model checks and separate concurrent publication checks passed, but its full twelve-pair comparison and profile evaluation were not completed. It supplies no completed confirmation result. Do not calculate a winning claim from the partial pairs or launch its proposed replication automatically.

## What the profiler establishes

The assigned, unchanged `leepoly/sm-profiler` provides per-block/warp event ranges. Task identities are reconstructed from frozen deterministic FIFO queues and checked against counts, types and ownership; they are not directly emitted task IDs.

Workers spend substantial recorded time waiting for producer dependencies. Many waits are necessary. A work/P bound ignores dependency chains, so its gap is not pure scheduler overhead. Scheduler queue waiting also does not directly equal recoverable computation time.

Full instrumentation perturbs timing. We use uninstrumented invocation latency for performance claims and separate traces for explanation. Producer signaling issue-end is not a proven upper bound on counter visibility; older inferred readiness/detection intervals must not be presented as exact scheduler delay or guaranteed recoverable time. GPU clocks are not cross-aligned.

The earlier one-to-four-GPU baseline study also measured faster execution with additional GPUs. That is resource scaling, separate from the 1.61% implementation comparison; the percentages must not be combined.

**Dec 3–6: per-task handoff traces.** `MPK_HANDOFF_TRACE` (branch `team24/handoff-latency`) records, per task, `%globaltimer` at poll start, poll end, barrier end, execute end and signaling end, with task IDs emitted directly. It adds about 0.7 ms to FIFO (156.34 vs 155.63 ms). Findings:

- **Signaling end is not the visibility point:** consumers leave their poll about 0.4 µs before the producer's signaling ends, because the producer still waits for its atomic's return value. Handoffs are measured from the producer's execute end.
- **Dependency handoff** (≈850K local handoffs, 4 GPUs): producer execute end → consumer sees its input 960 ns median (p95 1,344 ns); block barrier 96 ns; whole handoff 1,056 ns. A dependency check on an already-satisfied input costs 608 ns. The barrier is not worth optimizing; the rest is memory-ordering latency.
- **Critical path, 1 GPU:** covers 250.02 of 250.03 ms; 96.9% task compute (QKV/gate-up GEMMs 124 ms, output/down GEMMs 66 ms, attention 42 ms); handoffs 5.2 ms (2.1%); gaps between tasks on one worker 2.7 ms (1.1%). **At most 7.9 ms (3.2%) of the invocation is scheduler time on the critical path**, matching the November ~8 ms estimate from a different method.
- **Critical path, 4 GPUs (rank-local view):** 90.9% compute, with send tasks 19.6 ms (12.5%); handoffs 5.5 ms; same-worker gaps 8.8 ms.
- **Why stealing and reordering cannot win here:** ready producers start a median 1.85 µs after becoming ready (November profiler), less than the cost of a steal or a reorder decision.

## Where the code and evidence live (Dec 3–6)

All branches start from `3c655e5` and keep FIFO as the default; every change is opt-in.

| Branch | Contents | Evidence |
|---|---|---|
| `team24/mpk-scheduler-study` | Work stealing (flat, group-first, hierarchical, targeted), benchmark harness | `experiments/scheduler-alternatives-20261203/` (`results/` holds the timing CSVs) |
| `team24/comm-granularity` | `MPK_ALLREDUCE_TASKS`, generalized local-readiness check | `experiments/comm-granularity-20261206/` |
| `team24/handoff-latency` | `MPK_HANDOFF_TRACE`, handoff and critical-path analysis | `experiments/handoff-latency-20261206/` |
| `team24/weight-prefetch` | `MPK_WEIGHT_PREFETCH_BYTES` | `experiments/weight-prefetch-20261203/` |
| `team24/early-dispatch` | `MPK_EARLY_DISPATCH`, cross-pass pipelining bound | `experiments/early-dispatch-20261206/` |

**Environment changes (Dec 3).** NERSC removed the `openmpi/5.0.7` install on December 2. The project environment was rebuilt with the same pinned Python packages (torch 2.6.0+cu124, transformers 4.57.1, NVSHMEM 3.5.21; `tg4perfetto` from GitHub as `requirements.txt` specifies) plus conda-forge OpenMPI 5.0.8, and unpacked to node-local `/tmp` because `$PSCRATCH` small-file reads were very slow (`import torch` took 110–137 s). Runs use 40 GB A100 nodes (`-C gpu&hbm40g`) unless noted. Absolute FIFO latency differs by node (about 155 ms on 40 GB, 145 ms on 80 GB nodes), so every comparison is within one job. Ravnoor's documented helper with `--snapshot-dir` measured 153.2 ms vs 145.1 ms without snapshots on the same 80 GB node: compare only runs from the same harness.

**Correctness fix generalized (Dec 6).** The local-readiness check (`MPK_LOCAL_REDUCE_READY`) required each reduction to have one local producer tile of identical shape. With coarser all-reduce tasks a reduction spans several producer tiles; the check now accepts the producers' shared completion event only when they tile the reduction input exactly (same rows and strides, contiguous, no overlap, count equal to the event's trigger count), and still raises otherwise.

## Next deliverables

1. Preserve the selected FIFO configuration, the local-readiness correctness fix, raw measurements and rejected experiments. Keep unsuccessful policies opt-in.
2. Present the supported results under their correct labels: zero-lending as an implementation result, all-reduce granularity as a task-granularity result (about −7%, −8% combined), and the negative scheduling-policy results with the trace explanation (critical path is compute; handoffs ≈1 µs; ready work starts within ≈2 µs).
3. Decide with the advisor whether the granularity result counts toward the project's speedup claim, and whether cross-pass pipelining (≤24–31% bound, weeks of runtime work) is worth pursuing.
4. Complete the assignment's remaining second-model and GPU-count evaluation with fixed configurations.
5. Prepare a reproducible patch/PR (merging the opt-in branches), concise report and final poster. State that the full two-model evaluation matrix is still incomplete.

# Consolidated MPK findings

**One modest FIFO implementation gain is supported by a dedicated confirmation experiment. No new task-ordering policy has demonstrated a reliable gain over FIFO. Later hill-climbing has not established another improvement. Further searching is paused at the user's request.**

## The improvement we actually measured

For Qwen3-8B, batch 1, 115 formatted prompt tokens, three generated tokens and four A100s:

| Configuration | Median of six process medians |
|---|---:|
| Original FIFO implementation | 156.333 ms |
| FIFO-preserving zero-lending runtime | 153.814 ms |

That is **1.61% lower median latency**, or a 1.0164× ratio. The mean paired benefit is **2.162 ms**, with descriptive 95% t interval **[0.840, 3.484] ms**. All six fresh pairs favor the candidate. Each process has ten warmups and thirty measured invocations; each invocation uses the maximum rank-local CUDA-event duration across four GPUs. The process pairs are the statistical units.

These numbers were independently recomputed from the saved per-rank trial JSON files during this consolidation. All 2,328 saved rank-trial numerical checks were inspected, including agreement of the selected active-row tensors with FIFO. This is a fixed prefill/decode invocation measurement, not a single-layer measurement or an independent complete-model reference proof.

## How we found it

While investigating dynamic scheduler-to-compute lending, we created a control with **zero borrowed blocks**. It retained an alternative compiled worker-entry path, explicit worker state, preparation synchronization and runtime bookkeeping, but restored original FIFO control-event routing.

Both configurations have **100 workers, eight scheduler blocks, the same task graph and the same per-worker FIFO task order**. Full traces checked identical worker assignments across all seventeen graph passes. Role counters are zero: no block switches between scheduling and computation in the winning configuration. Attention/GEMM implementations and task tiles are unchanged in this comparison.

We know which configuration was faster. **We have not isolated the internal cause.** Code generation, runtime memory layout and execution timing all differ. We must not attribute this gain to work stealing, producer priority, readiness bitmaps or dynamic reassignment. “Split” here describes the worker-entry implementation, not two separately launched MoE stages.

## Strength and limits of that result

The candidate was selected using an earlier three-pair experiment whose interval included zero. The six confirmation pairs were collected separately, in a new allocation, with counterbalanced order; the earlier screening observations were excluded. Thus the effect direction appeared in two allocations, and one fresh confirmation interval was positive.

This is meaningful evidence for a small improvement on the tested workload. It **does not meet the later, stricter standard of two positive twelve-pair confirmation experiments**, and it does not establish a general speedup across models, batches or GPU counts. Calling it a supported workload-specific implementation result is more accurate than claiming a new scheduling algorithm won.

The detailed measurements and source records are in [the confirmation report](experiments/zero-split-confirmation-20261123/README.md), [raw paired results](experiments/zero-split-confirmation-20261123/process-results.csv), and [the earlier identity controls](experiments/fifo-identity-20261123/README.md).

## What else we learned

| Work | Defensible finding |
|---|---|
| Ready-first, producer-priority and published local bitmap prototypes | Implemented and tested. Their reported pilots were slower; they did not establish a successful replacement for FIFO. Older token-only validation is weaker than the later tensor checks. |
| Static critical-path priority | Reordering could put an incoming reduction wait ahead of an outgoing send needed by another GPU. A dependency-only priority score missed ordering constraints imposed by worker queues. The tested policy regressed. |
| Dynamic scheduler lending | Implemented. Re-entry-state and missing local-producer readiness problems were investigated and repaired. Corrected lending variants remained slower in the reported comparisons. Incorrect runs are diagnostic evidence, not performance baselines. |
| Hierarchical prototype | A coarse GPU-0 graph-pass admission coordinator was implemented. Its initial runs do not constitute a complete validated global ready-task scheduler or a demonstrated speedup. |
| Static worker/scheduler allocation | A 106-worker/two-scheduler candidate looked promising. Eight-pair confirmation gave +0.785 ms with interval [−0.283,+1.853] ms, so no reliable gain was established. |
| Cross-worker stealing | Analyzed, not implemented or benchmarked. Trace-based opportunity estimates do not demonstrate a stealing speedup. |
| Later runtime optimizations | Descriptor prefetching, queue specialization, cooperative dispatch, ring indexing, completion signaling, metadata, counter placement and counter width did not establish further gains over the selected incumbent in their completed comparisons. Some local metrics improved without improving invocation latency. |

The latest deferred-acquire experiment was **stopped during its planned confirmation at the user's request**. Its initial 1,760 model checks and separate concurrent publication checks passed, but its full twelve-pair comparison and profile evaluation were not completed. It supplies no completed confirmation result. Do not calculate a winning claim from the partial pairs or launch its proposed replication automatically.

## What the profiler establishes

The assigned, unchanged `leepoly/sm-profiler` provides per-block/warp event ranges. Task identities are reconstructed from frozen deterministic FIFO queues and checked against counts, types and ownership; they are not directly emitted task IDs.

Workers spend substantial recorded time waiting for producer dependencies. Many waits are necessary. A work/P bound ignores dependency chains, so its gap is not pure scheduler overhead. Scheduler queue waiting also does not directly equal recoverable computation time.

Full instrumentation perturbs timing. We use uninstrumented invocation latency for performance claims and separate traces for explanation. Producer signaling issue-end is not a proven upper bound on counter visibility; older inferred readiness/detection intervals must not be presented as exact scheduler delay or guaranteed recoverable time. GPU clocks are not cross-aligned.

The earlier one-to-four-GPU baseline study also measured faster execution with additional GPUs. That is resource scaling, separate from the 1.61% implementation comparison; the percentages must not be combined.

## Next deliverables

1. Preserve the selected FIFO configuration, the local-readiness correctness fix, raw measurements and rejected experiments. Keep unsuccessful policies opt-in.
2. Present the small supported implementation result and the negative scheduling results clearly. Explain which proposed mechanisms were actually implemented.
3. Complete the assignment's remaining second-model and GPU-count evaluation with fixed configurations, rather than resuming a speedup search.
4. Prepare a reproducible patch/PR, concise report and final poster. State that the full two-model evaluation matrix is still incomplete.

No additional GPU study or hill-climb continuation is authorized by this consolidation.

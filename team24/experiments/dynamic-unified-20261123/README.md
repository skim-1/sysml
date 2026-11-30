# Further scheduler hill climbing: unified lending

The new implementation passes the recorded correctness checks but remains slower than FIFO. Four fresh processes per arm give a median of process medians of **155.246 ms for FIFO** and **172.291 ms for the selected lending variant** (10.98% longer). We reject this implementation as a performance improvement. The main working runtime was not changed by this experiment.

![Screening and fresh-process comparisons](latency-results.png)

## What changed and why

The previous lending kernel contained two inlined worker execution paths and scheduler state that survived across computation. Its compiled instruction count was almost twice FIFO's. We tested whether one shared worker call site plus shared-memory checkpoint/restore of scheduler state would remove the slowdown. The task graph, task math, queue order, dependencies and communication payload stayed fixed.

All variants initially have 100 compute blocks. Eight scheduler blocks include 2, 4 or 6 lenders, giving peak compute capacity 102, 104 or 106 without exceeding 108 physical blocks per GPU. This is actual scheduler-to-compute role switching. The control uses 100 fixed workers and 8 fixed scheduler blocks.

| Screening configuration | Median invocation ms |
|---|---:|
| FIFO 100/8 | 155.128 |
| Earlier lending 104 | 172.957 |
| Unified lending 102 | 173.697 |
| Unified lending 104 | 173.206 |
| Unified lending 106 | 173.971 |

The screen selected `compile-unified104`. Selection timings are excluded from the fresh holdouts. Every process uses 10 warmups and 30 measured invocations; a sample is the maximum of the four rank CUDA-event durations. Ranks and repetitions within a process are not independent process trials. The eight holdout processes used balanced order, fixed before execution. No additional trials were added to seek a favorable result.

## What the compiler measurements establish

| Kernel | Static instructions | Registers/thread | Stack bytes | Static LDL / STL |
|---|---:|---:|---:|---:|
| dynamic-control | 21,288 | 255 | 896 | 227 / 210 |
| reference | 11,080 | 255 | 368 | 43 / 43 |
| unified102 | 13,568 | 255 | 976 | 242 / 213 |
| unified104 | 13,568 | 255 | 976 | 242 / 213 |
| unified106 | 13,568 | 255 | 976 | 242 / 213 |

These are static instruction counts and compiler allocations, not executed instruction counts. The unified kernel is smaller, but its reported stack allocation and static local-load/store counts remain high. The experiment rejects the simple claim that eliminating duplicated code is sufficient. It does not prove that stack traffic causes the remaining slowdown. A future compiler/role-state experiment needs to reduce that actual cost and measure it.

## New concrete lead: lending begins too late

![Delay for the same early send tasks](lender-startup.png)

The four borrowed workers' first tasks in every pass are sends. We matched all 272 of these sends to the identical task IDs under FIFO and confirmed input readiness using the local producers' signaling ends. Median readiness-to-send execution is **1131.488 µs with lending**, versus **1.632 µs for the same sends with FIFO**. The lending median readiness-to-first-poll interval is 1128.016 µs: the delay occurs before these workers begin checking their first task's dependency. In FIFO, all 272 corresponding polls already began before confirmed readiness.

The source explains a concrete restriction: each lending block enqueues its assigned portion of the **entire graph pass**, waits for the borrowed queue's finite endpoint, and only then becomes a worker. No earlier timed task occupies that borrowed worker in this epoch. These early sends can therefore sit ready while their worker is still serving as a scheduler. For GPU 0, sends 102/103 supply reduction 293 on GPUs 2/3; sends 104/105 supply reduction 294 on GPUs 1/2. They carry the first layer's attention-projection tiles.

This is a measured delayed-send opportunity, not a complete attribution of the 11% slowdown. The intervals include dispatch, role admission, descriptor load and instrumentation; overlapping delays cannot be added as wall-time savings. None of these first sends lies on the selected *relaxed* modeled longest paths, which omit dispatch/role-admission timing. We have not established their effect on the uninstrumented end-to-end critical path.

**The strongest next lending experiment is earlier, bounded handoff:** publish a safe prefix of work, execute its borrowed-worker portion, and resume publication. Compare a few chunk sizes with whole-pass lending and FIFO. Every phase needs a correctly published finite queue endpoint, preserved ownership/cursors, and a progress argument that a worker cannot wait for an input whose publication requires its own blocked scheduler. This design is proposed, not implemented or benchmarked in this run. It may recover the lending regression without beating FIFO.

## Assigned-profiler results

![Worker phase accounting](worker-phase-accounting.png)

The chart divides recorded worker phase sums by each configuration's logical worker count and averages four ranks. Yellow includes required waiting for unfinished producers; it is not all avoidable scheduler overhead. Compute and communication ranges are timed tasks, not arithmetic utilization. Nested local-reduction guard ranges are excluded from additive totals. Scheduler ranges overlap worker execution and must not be added to the worker totals. Instrumented timings are analyzed separately from bare latency. Raw per-block timelines remain in the saved CSVs and compact timeline arrays.

| Instrumented bound / span, ms | FIFO | Unified lending |
|---|---:|---:|
| Task work / peak workers | 78.873 | 78.415 |
| Data-dependency chain | 159.424 | 167.029 |
| Data + worker-queue chain | 172.470 | 178.522 |
| Maximum rank actor span | 220.310 | 247.617 |


These nested bounds hold recorded task durations fixed and assign zero cost to unmeasured dispatch/signaling/transport. They include verified FIFO ownership/order and sequential pass boundaries. The maximum rank span uses separate local GPU clocks; it is not a clock-aligned global span. Differences between these bounds are constraints, not additive causal overhead buckets or predicted speedups. Peak worker capacity is 100 for FIFO and 104 for the selected lending variant.

Across the same timed task counts, mean summed task duration per rank rises by 3.40%; sends rise by 6.07% and attention tasks by 12.44%. These are descriptive changes in one instrumented invocation per arm. Different placement, code generation, resource contention and profiler effects are not separated. They are not a claim that the attention algorithm changed. The dominant phase increase is other local dependency polling, approximately 110.0 to 138.5 ms per worker; remote reduction polling decreases, approximately 7.3 to 4.7 ms. Thus the trace does not support calling the regression extra network waiting alone.

## Workload and validation

Perlmutter job **61856815**, four A100s, Qwen3-8B, batch 1, formatted 115-token prompt, three generated tokens, 17 graph passes, eight-token chunks, LM-head partitions fixed at 100. Prompt: `"Explain how a GPU executes tasks. " * 12`. All cases retain two alternating communication buffers and the local reduction-input readiness check.

The 2,088 captured rank/trial records pass token, event-counter, partial-argmax, reduction-consistency and compared active-row tensor checks. Logits, RMSNorm, attention reduction and MLP outputs match the FIFO reference element for element. This is reference agreement, not independent full-model PyTorch verification. All 60 exact rank/configuration graph comparisons pass; details are saved in `identical-task-graphs.json`. CPU checks exercise the actual dispatch helper through 17 role transitions and verify default/configuration/cache behavior; they do not replace the GPU checks.

An additional 1,284 dynamic rank/trial checks verify exactly 17 compute-role returns and the exact expected borrowed-task cursor counts. Both assigned-profiler traces reconstruct 509,082 timed tasks per rank against the captured FIFO queues and task types. The assigned profiler remains at commit `71fb1c1629ded75ada34422951f264aa2f3a0832`, with no library changes.

## What else is worth trying

1. **Earlier bounded lending handoff.** Test the newly identified restriction above before further cosmetic compiler refactors. This directly changes when already-ready send producers receive compute capacity.
2. **Stall-triggered look-ahead with complete readiness.** Keep FIFO's fast path when its oldest task is ready. Scan only after it blocks, and include the reduction's additional local input in eligibility. Tune bounded windows and probe frequency. This is different from our earlier always-scanning implementation. The observed overlap is short, so any gain may be small.
3. **Cooperative scheduler dispatch.** Let scheduler-warp lanes distribute a batch of queue writes rather than leaving every write to lane zero. Preserve exact worker ownership, order, release publication and control handling. This differs from the earlier single-thread publication-batch sweep. Profile dispatch cost first; it may already be too small to matter.
4. **Group-local batched stealing, lower priority.** Persistent local queues and batched claims are research-backed designs, but our [earlier stealing analysis](../work-stealing-analysis-20261117/README.md) found little confirmed useful work here, mostly already privately prefetched. An ownership protocol and measured claim cost are prerequisites. We should not promise a gain from a complex stealer on these traces.

The additional CPU hill climb evaluated 84 task placements. None passed the full 17-pass replay improvement gate, so none was sent to the GPU. See the [search, primary-source links and candidate rationale](../placement-hillclimb-20261123/RESEARCH_AND_PLAN.md). These fixed-duration replay results are not measured inference latency. Neither attention nor GEMM tiling/math was modified.

## Reproduction and evidence

`run-unified.sh` contains the exact GPU commands; `submitted-script.sh` preserves Slurm's submitted copy. `add-unified-lending.py` and `unified_lending.cuh` describe the isolated implementation; `executed-source-overlay.tar.gz` and `source-sha256.json` preserve executed source. The FIFO and earlier-lending controls reuse the previously validated compiled kernels named explicitly in the driver. New unified variants compile from this run's frozen source. Library hashes preserve that distinction.

`latency-summary.json`, `measured-invocations.csv`, `confirmation-summary.json`, `correctness-analysis.json`, `compiler-resource-audit.json`, `profile-accounting.json`, `wait-causes-and-global-bounds.json`, `task-duration-comparison.json` and `lender-startup-analysis.json` contain the numbers and startup witnesses. `compact-evidence.tar.gz` retains per-rank trial records and logs. Full tensor snapshots, compiled kernels and raw assigned-profiler CSV/Perfetto exports stay under `/pscratch/sd/r/rb895/team24-mpk/runs/dynamic-unified-20261123-24/`.

```sh
sbatch /pscratch/sd/r/rb895/team24-mpk/runs/dynamic-unified-20261123-24/run-unified.sh
```

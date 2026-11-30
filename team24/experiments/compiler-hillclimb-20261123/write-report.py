"""Write the completed report from saved measurements, not assumed speedups."""
from pathlib import Path
import csv,json,statistics as st
p=Path(__file__).resolve().parent
read=lambda n:json.loads((p/n).read_text())
h=read('holdout-summary.json');checks=read('correctness-analysis.json')['rank_trials']
summary=read('search-summary.json');cpu=read('cpu-validation.json')
ref=h['arms']['reference'];cand=h['arms']['candidate'];ci=h['descriptive_95pct_t_interval_ms']
if h['interval_excludes_no_benefit']:
    verdict='The selected arrangement is faster in these six process pairs. A second allocation is needed to test repeatability; this is not proof of a globally optimal schedule.'
elif ci[1]<0:
    verdict='The selected arrangement is slower than FIFO in these six process pairs. Keep original FIFO as the confirmed baseline; a better fixed-duration training score did not produce a GPU speedup.'
else:
    verdict='This search does not establish a repeatable GPU speedup over FIFO. The paired interval includes no benefit. Keep original FIFO as the confirmed baseline.'
arms='\n'.join(f'| {label} | '+', '.join(f'{v:.3f}' for v in row['process_medians_ms'])+f' | {row["median_process_ms"]:.3f} |' for label,row in [('Original FIFO',ref),('Selected compiled arrangement',cand)])
models='\n'.join(f'| {r["family"]} | {r["evaluated"]:,} | {r["moved_slots"]:,} | {1000*min(r["modeled_reduction_ms"]):.3f}–{1000*max(r["modeled_reduction_ms"]):.3f} |' for r in summary)
warm_text=''
if (p/'warm-model-check.json').exists():
    warm=read('warm-model-check.json')
    warm_text='\nA later FIFO trace with ten warmups was excluded from search and selection. Its fixed-duration model check gives these bound reductions: '+', '.join(f'{r["family"]}: {r["reduction_ns"]/1000:.3f} µs' for r in warm['results'])+'. These are another model check, not another uninstrumented GPU benchmark.\n'
profiles=read('profile-accounting.json');bounds=read('wait-causes-and-global-bounds.json')
phase_table='| Separate instrumented invocation | Compute | Send tasks | Dependency polling | Block barrier | Queue/load | Signaling | Other |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
for name in ['profile-reference','profile-candidate']:
    rows=[r for r in profiles if r['case']==name];assert len(rows)==4
    vals=[st.mean(r['phases_ms_per_worker'].get(k,0) for r in rows) for k in ['compute','communication','dependency_poll','block_barrier','queue_load','completion_signaling']]
    vals.append(st.mean(r['unclassified_ms_per_worker'] for r in rows));phase_table+=f'| {name} | '+' | '.join(f'{v:.3f}' for v in vals)+' |\n'
bound_table='| Instrumented model, ms | Work / workers | Data chain | Data + FIFO chain | Maximum rank actor span |\n|---|---:|---:|---:|---:|\n'
for r in bounds:
    bound_table+=f'| {r["case"]} | {r["pooled_work_bound_ms"]:.3f} | {r["cross_gpu_dependency_chain_bound_ms"]:.3f} | {r["fixed_queue_chain_bound_ms"]:.3f} | {r["maximum_rank_actor_span_ms"]:.3f} |\n'
valid=read('completeness-validation.json');graphs=read('graph-plan-validation.json')
assert len(checks)>=2560
for r in checks:
    assert r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count']
    assert not r['attention_reduction_mismatching_elements'] and not r['mlp_reduction_mismatching_elements']
    assert len(r['same_prefix_comparison'])==4 and all(v['mismatching_elements']==0 for v in r['same_prefix_comparison'].values())
text=f'''# Compiler-side FIFO schedule hill climb

**Implemented and tested on four A100s, job 61895493.** We searched **6,401 arrangements**, then tested the three selected schedule families on the GPU. The selected family is **{h['selected']}**. {verdict}

A [separate runtime-configuration confirmation](../zero-split-confirmation-20261123/README.md) found a faster implementation of FIFO. It keeps the original task order; that result is not evidence that these reordered plans helped.

## Actual GPU result

| Arrangement | Six fresh process medians (ms) | Median of process medians (ms) |
|---|---|---:|
{arms}

The mean paired benefit, FIFO minus candidate, is **{h['mean_paired_benefit_ms']:.3f} ms**, with a descriptive 95% t interval **[{ci[0]:.3f}, {ci[1]:.3f}] ms**. Positive values favor the candidate. The ratio of median process times is {h['median_ratio_speedup']:.5f}×. The six process pairs are the uncertainty units; the 360 measured invocations inside them are repeated measurements. Screening results are excluded.

![GPU screening and independent paired confirmation](gpu-latency.png)

## Why optimize the compiler arrangement?

MPK's compiler already creates a valid task graph and an initial task order. That does not establish a performance-optimal arrangement. The runtime then distributes those positions across worker queues in round-robin order; each worker consumes its queue as FIFO. Changing descriptor order can change both the worker assigned to a tile and its position inside that worker's queue.

Our earlier static-priority policy reordered tasks without adequately modeling the worker queue constraints and delayed sends behind reductions. A smaller placement search kept every worker's task IDs ascending and failed its full-17-pass model check. This search expands the neighborhood to swaps, insertions and rotations of independent tiles within an operation, evaluates data **and FIFO edges**, and scores all 17 passes on three earlier duration captures.

The hypothesis was that an improved offline arrangement could start important producers earlier while avoiding the runtime checking and role transitions of earlier alternatives. This is an alternative compiled queue arrangement, not a work-stealing or dynamic-reassignment implementation.

## What changed

`apply-compiled-plan.py` permutes the `all_tasks` descriptors in MPK's host-loaded task-graph JSON. MPK's existing `construct_task_graph` reads that JSON before execution. The GPU shared libraries are **byte-identical to the original FIFO libraries**; no extra scan, dispatch-table lookup or priority computation is added to the kernel.

The three families expand the permitted changes:

1. **Math:** reorder independent math tiles within their operator stage.
2. **Communication:** also reorder sends within their send stage.
3. **Reductions:** also reorder independent reductions within their reduction stage; this search starts from the selected communication plan.

All stage boundaries remain fixed. All sends remain before their reduction stage, avoiding the previous send/reduction inversion. Attention descriptors and positions, embedding/control/END positions, tensor math, tile sizes, metadata and event definitions stay fixed. Each original descriptor occurs exactly once. Storage task IDs are relabeled by the permutation, with a saved new-slot-to-original-task map; the semantic graph is unchanged under that relabeling.

For example, in the third plan on rank 0's first pass, original reduction task 315 moves from dispatch slot 315 to 316, and from worker 13 to 14. Its inputs, outputs, numerical operation and event IDs remain attached to the same descriptor. This illustrates the change; it is not an isolated speedup claim.

## Hill-climb method and model results

The search uses measured compute/send task durations from the assigned SM-profiler captures in runs 20, 24 and 25. For every proposed arrangement, it reconstructs a four-rank, 17-pass graph with declared dependencies, own-GPU reduction readiness and the induced worker FIFO order. It computes the longest weighted path in that graph. The objective first minimizes the worst normalized bound across the three captures and then the mean. Random seeds are fixed. No GPU clock alignment is assumed.

| Family | Arrangements evaluated | Moved dispatch slots across four ranks | Modeled bound reduction across training captures (µs) |
|---|---:|---:|---:|
{models}

![Compiler search, training models only](compiler-search.png)

The broadest selected plan reduces these model bounds by only about 0.078 ms, roughly 0.045%. That is a small improvement in this search neighborhood, not a maximum possible GPU speedup or a proof that FIFO is optimal.

The model holds measured task durations fixed and relaxes dispatch, signaling and transport costs to zero. Reordering can change contention and measured task durations on real hardware. Instrumented model bounds around 172 ms must not be subtracted from uninstrumented invocation times around 156 ms: they refer to different executions.
{warm_text}

## GPU experiment

Workload: Qwen3-8B, four A100s on one Perlmutter node, batch 1, raw prompt `"Explain how a GPU executes tasks. " * 12`, 115 formatted prompt tokens, three generated tokens and 17 graph passes. Resources are 100 workers and eight scheduler CTAs per GPU, with 100 head partitions, two receive buffers and the local-reduction readiness guard.

One fresh process screens each candidate family, plus original FIFO. Every process has ten warmups and 30 measured invocations. The numerically valid family with the smallest screening median is selected. Six new counterbalanced pairs then compare it against FIFO; these measurements do not select the candidate. Each invocation is measured by CUDA events, using the maximum rank-local duration across four ranks. It covers the fixed prefill/decode invocation, not a single transformer layer.

## What the assigned SM profiler records

One separate instrumented invocation per arm follows ten warmups. Each worker records queue/load, dependency polling, a block barrier, task execution and completion signaling. Scheduler markers record queue wait and event/dispatch work. The assigned profiler itself is unchanged. The exact raw ranges remain in CSV/native JSON; sampled timelines can hide microsecond events.

The following values are summed worker ranges divided by 100, then averaged across the four ranks, in ms per worker. They are time accounting, not an additive causal breakdown of scheduling overhead. The local readiness guard is nested inside polling and is not added again.

{phase_table}

![Assigned-profiler worker timelines](worker-timelines.png)

{bound_table}

Each bound uses its own instrumented task durations. The work bound averages total task time over processors. The data-chain bound retains required dependencies. The FIFO bound also retains queue order. The actor span is the maximum rank-local span, without aligning GPU clocks. These differences do not isolate dispatch, networking, memory contention or arithmetic time. Scheduler ranges overlap worker ranges and cannot be added as serial wall time.

`semantic-profile-comparison.json` matches each reordered task back to its original descriptor. It verifies unchanged worker ownership by dispatch slot on all four ranks and reports changed ownership by original task. Local ready-to-execution intervals are bracketed by producer signaling markers; they include runtime/barrier/tracing costs and are not queue-only latency. Remote readiness is not inferred by comparing unsynchronized GPU timestamps.

## Validation and limits

- An independent Python replay matches the native C++ bound exactly for every selected plan and all three duration captures.
- Every plan passes **896,832** producer/consumer dependency-edge checks, including own-GPU reduction guards. Those edges and every induced FIFO edge follow the proposed global stage order, so this model has no queue/dependency cycles.
- Stage checks verify disjoint writable tile intervals and reject intra-stage producer dependencies. These support the allowed permutations; they are not a formal proof of all CUDA side effects or memory ordering.
- All **{len(checks):,} rank/trial records** pass output-token, event-counter, partial-argmax, final-reduction and selected final active-row tensor checks. The compared logits, RMSNorm, attention-reduction and MLP values agree bitwise with FIFO. This is FIFO agreement, not an independent complete-model reference test.
- All **{len(graphs)}** case/rank graph checks validate exact descriptors under the declared permutation, unchanged events/first-task list and matching FIFO library hashes.

This covers one model, one prompt/batch and one four-GPU allocation. It does not complete the two-model or GPU-count matrix. The search explores a constrained neighborhood and does not solve the global scheduling optimization problem.

## Files and reproduction

`prepare-search.py` freezes input graphs, durations and stage safety checks. `search.cc` performs the hill climb. `validate-search.py` independently checks the selected plans. `best-maps.json`, `communication/best-maps.json` and `reductions/best-maps.json` contain the actual plans. `search-history.jsonl` files record every evaluated candidate and acceptance decision.

`run-compiler-search.sh` and `submitted-script.sh` contain the actual GPU commands. `screening-selection.json` records selection; `holdout-summary.json` and `latency-summary.json` contain the measurements. `graph-plan-validation.json`, `correctness-analysis.json` and `completeness-validation.json` contain the checks. `source-sha256.json` records executed library, graph, plan and raw trace identities. `executed-plan-metadata.tar.gz` retains the executed JSON graphs and compatibility metadata.

Remote run: `/pscratch/sd/r/rb895/team24-mpk/runs/compiler-hillclimb-20261123-27`.

Local CPU search commands (from the project directory):

```sh
work/plot-env/bin/python outputs/compiler-hillclimb-20261123/prepare-search.py
clang++ -O3 -std=c++17 outputs/compiler-hillclimb-20261123/search.cc -o outputs/compiler-hillclimb-20261123/search
outputs/compiler-hillclimb-20261123/search outputs/compiler-hillclimb-20261123/model.bin outputs/compiler-hillclimb-20261123 2000 20261123
work/plot-env/bin/python outputs/compiler-hillclimb-20261123/prepare-search.py --communication
outputs/compiler-hillclimb-20261123/search outputs/compiler-hillclimb-20261123/communication/model.bin outputs/compiler-hillclimb-20261123/communication 2000 20261124
work/plot-env/bin/python outputs/compiler-hillclimb-20261123/prepare-search.py --reductions
```

The reduction search uses `search-v2` with 2,500 iterations, seed 20261125 and `reductions/initial-maps.bin`, the frozen selected communication plan. The final source reproduces the same search semantics for all three families. `inputs.tgz` retains the three training captures; `model-audit.json` and each family audit contain hashes. CPU model checks are separate from measured GPU results.
'''
(p/'README.md').write_text(text)
with (p/'process-results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['arm','process','median_max_rank_ms']);w.writeheader()
    for arm,a in h['arms'].items():
        for i,v in enumerate(a['process_medians_ms'],1):w.writerow(dict(arm=arm,process=i,median_max_rank_ms=v))
print('Wrote completed report and process-results.csv')

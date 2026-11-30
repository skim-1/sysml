"""Write the concise result from validated data, without hand-entered timings."""
from pathlib import Path
import csv
import json

p = Path(__file__).resolve().parent
s = json.loads((p / 'validation-summary.json').read_text())
rows = list(csv.DictReader((p / 'paired-results.csv').open()))
lo, hi = s['primary_paired_t_95ci_ms']
if lo > 0:
    lead = 'The final paired test supports a small latency improvement for FIFO with 106 workers and 2 scheduler blocks on this workload.'
    recommendation = 'Use the 106-worker / 2-scheduler configuration as the measured candidate for this workload. Keep the same 100 head partitions, two communication buffers and local-producer readiness fix. The default configuration has not been changed.'
elif hi < 0:
    lead = 'The final paired test found the 106-worker / 2-scheduler candidate slower on this workload.'
    recommendation = 'Keep the 100-worker / 8-scheduler reference for this workload. The tested larger-pool candidate does not justify replacing it.'
else:
    lead = 'The final paired test did not establish a reliable speedup for FIFO with 106 workers and 2 scheduler blocks.'
    recommendation = 'Keep the 100-worker / 8-scheduler reference as the performance baseline. The 106-worker candidate remains available for experiments; its small timing difference is not a confirmed improvement.'
table = '\n'.join(f"| {r['pair']} | {float(r['reference_ms']):.3f} | {float(r['candidate_ms']):.3f} | {float(r['reference_minus_candidate_ms']):+.3f} |" for r in rows)
text = f'''# Final scheduler-allocation confirmation

{lead}

The reference averaged **{s['reference_mean_of_process_medians_ms']:.3f} ms** and the candidate **{s['candidate_mean_of_process_medians_ms']:.3f} ms**, using the mean of eight independent process medians per configuration. The paired mean reduction was **{s['primary_mean_paired_reduction_ms']:+.3f} ms**; its 95% paired t interval was **[{lo:+.3f}, {hi:+.3f}] ms**. Positive values favor the candidate. This is {s['relative_reduction_of_mean_process_medians_percent']:+.2f}% relative to the reference mean. The candidate was faster in {s['candidate_faster_pairs']}/8 pairs.

![Paired uninstrumented validation](paired-validation.png)

## What changed

We kept FIFO and changed the static resource split from 100 compute workers + 8 scheduler blocks to 106 workers + 2 schedulers. Both use 108 physical blocks on each A100. There are still four GPUs.

The demo used to tie LM-head partition count to worker count. We added `--lm-head-partitions 100` so all comparisons execute the same 100 head tiles and partial-argmax tasks. All {s['identical_graph_checks']} rank/configuration graph comparisons match exactly. No attention or GEMM implementation was modified. This is a resource-allocation configuration, not dynamic reassignment.

The implemented dynamic-lending policies were tested separately with genuinely larger peak worker pools. They were slower in screening: about 172 ms against 156 ms for the reference. Polling/backoff, publication, placement and polling-scope experiments also failed to show a clear repeated improvement. See the [full experiment report](../worker-capacity-20261122/README.md) and [earlier rounds](../polling-hillclimb-20261122/EXPERIMENTS.md).

## How the final test worked

Job `61853059` runs Qwen3-8B on four A100s, batch 1, a formatted 115-token prompt and three generated tokens. The prompt is `"Explain how a GPU executes tasks. " * 12`. Both configurations use two communication buffers and `MPK_LOCAL_REDUCE_READY=1`.

We fixed the plan before testing: eight pairs, balanced randomized order with seed 20261123, 10 warmups and 30 measured invocations per fresh process. Each sample is the maximum CUDA-event invocation duration across four ranks. Host tensor copies happen afterward. A process contributes its median; four rank timings are not independent samples. The primary statistic is the mean paired difference, with a two-sided Student t interval using seven degrees of freedom. We stopped after the planned eight pairs.

| Pair | Reference ms | Candidate ms | Reference − candidate ms |
|---|---:|---:|---:|
{table}

The eight pairs contain 480 measured holdout invocations. Including the anchor process and warmups, {s['checked_rank_trials']} recorded rank-trial checks pass: tokens, event counters, partial argmax, final reduction consistency and element-for-element agreement of compared active-row logits, RMSNorm, attention-reduction and MLP outputs. These are comparisons with the measured FIFO reference, not independent full-model verification against PyTorch.

## What the profiler tells us

The separate [assigned SM-profiler analysis](../worker-capacity-20261122/README.md#what-the-assigned-profiler-explains) reconstructs the task graph and worker timelines. Its cross-GPU dependency-chain bounds are about 160–164 ms. Adding the observed fixed-worker FIFO order raises those bounds by about 11–12 ms. That shows extra ordering constraints from fixed queues; it does not establish an 11–12 ms recoverable speedup.

Much polling happens while producers or their prerequisites are unfinished. A scheduling policy can give ready work an available worker, but cannot remove required calculations. Local readiness is bracketed by producer signaling ranges, so ready-to-start and detection intervals include uncertainty and profiler/runtime costs. Remote communication and signaling are not fully separated. Instrumented spans around 221–223 ms must not be compared directly with uninstrumented invocation times near 155 ms.

{recommendation}

This conclusion applies to one model, one prompt, batch 1 and four A100s. The t interval also depends on the paired-sample assumptions. It is not a general claim about all MPK workloads or completion of the project's full two-model/GPU-count matrix.

## Code, numbers and commands

Source links below refer to the local working checkout. The Perlmutter run keeps its frozen executed source in `source/`.

- [Working demo](../../work/mirage/demo/qwen3/demo.py): optional fixed head partitions and compatible buffers/grids.
- [Runtime Python wrapper](../../work/mirage/python/mirage/mpk/persistent_kernel.py): save/validate head partition metadata.
- [CPU regression](../../work/mirage/tests/check_fixed_head_partitions.py): configuration, invalid-option and cache checks against the actual code.
- [Isolated patch](../worker-capacity-20261122/head-partitions.patch) and [source backup](../worker-capacity-20261122/before-head-partitions.tar.gz).
- [Validation summary](validation-summary.json), [paired results](paired-results.csv), [all measured timing samples](latency-summary.json), [numerical checks](correctness-analysis.json), [graph identity checks](identical-task-graphs.json).
- [Prespecified plan](validation-plan.json), [exact submitted GPU script](run-validation.sh), [analysis](analyze-validation.py), [small evidence bundle](evidence-bundle.zip).

### Appendix: actual run

```sh
sbatch /pscratch/sd/r/rb895/team24-mpk/runs/worker-capacity-validation-20261123-22/run-validation.sh
```

The script contains every executed command and flag, uses four MPI ranks inside the GPU allocation, loads the frozen reference/candidate kernels and checks that all 16 holdouts completed. Full compiled kernels, tensor snapshots and raw traces remain in the corresponding Perlmutter run directories. The local compact archive retains raw trial records, logs and the executed source overlay.

An earlier attempt, job `61852468`, executed only its anchor and first candidate because MPI consumed the shell loop's input file. It is excluded from this validation. The corrected script reads the order into an array before launching MPI, passes `--stdin none` and rejects incomplete runs. All raw records of the excluded attempt are preserved in `../worker-capacity-confirmation-20261123/`.
'''
(p / 'README.md').write_text(text)
print('Final report generated from validated JSON and paired CSV.')

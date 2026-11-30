# Final scheduler-allocation confirmation

The final paired test did not establish a reliable speedup for FIFO with 106 workers and 2 scheduler blocks.

The reference averaged **156.305 ms** and the candidate **155.520 ms**, using the mean of eight independent process medians per configuration. The paired mean reduction was **+0.785 ms**; its 95% paired t interval was **[-0.283, +1.853] ms**. Positive values favor the candidate. This is +0.50% relative to the reference mean. The candidate was faster in 6/8 pairs.

![Paired uninstrumented validation](paired-validation.png)

## What changed

We kept FIFO and changed the static resource split from 100 compute workers + 8 scheduler blocks to 106 workers + 2 schedulers. Both use 108 physical blocks on each A100. There are still four GPUs.

The demo used to tie LM-head partition count to worker count. We added `--lm-head-partitions 100` so all comparisons execute the same 100 head tiles and partial-argmax tasks. All 68 rank/configuration graph comparisons match exactly. No attention or GEMM implementation was modified. This is a resource-allocation configuration, not dynamic reassignment.

The implemented dynamic-lending policies were tested separately with genuinely larger peak worker pools. They were slower in screening: about 172 ms against 156 ms for the reference. Polling/backoff, publication, placement and polling-scope experiments also failed to show a clear repeated improvement. See the [full experiment report](../worker-capacity-20261122/README.md) and [earlier rounds](../polling-hillclimb-20261122/EXPERIMENTS.md).

## How the final test worked

Job `61853059` runs Qwen3-8B on four A100s, batch 1, a formatted 115-token prompt and three generated tokens. The prompt is `"Explain how a GPU executes tasks. " * 12`. Both configurations use two communication buffers and `MPK_LOCAL_REDUCE_READY=1`.

We fixed the plan before testing: eight pairs, balanced randomized order with seed 20261123, 10 warmups and 30 measured invocations per fresh process. Each sample is the maximum CUDA-event invocation duration across four ranks. Host tensor copies happen afterward. A process contributes its median; four rank timings are not independent samples. The primary statistic is the mean paired difference, with a two-sided Student t interval using seven degrees of freedom. We stopped after the planned eight pairs.

| Pair | Reference ms | Candidate ms | Reference − candidate ms |
|---|---:|---:|---:|
| 1 | 155.066 | 154.639 | +0.427 |
| 2 | 155.081 | 156.205 | -1.124 |
| 3 | 156.264 | 155.477 | +0.787 |
| 4 | 156.392 | 154.380 | +2.013 |
| 5 | 157.850 | 156.934 | +0.916 |
| 6 | 156.486 | 155.751 | +0.735 |
| 7 | 154.924 | 155.342 | -0.418 |
| 8 | 158.375 | 155.430 | +2.945 |

The eight pairs contain 480 measured holdout invocations. Including the anchor process and warmups, 2720 recorded rank-trial checks pass: tokens, event counters, partial argmax, final reduction consistency and element-for-element agreement of compared active-row logits, RMSNorm, attention-reduction and MLP outputs. These are comparisons with the measured FIFO reference, not independent full-model verification against PyTorch.

## What the profiler tells us

The separate [assigned SM-profiler analysis](../worker-capacity-20261122/README.md#what-the-assigned-profiler-explains) reconstructs the task graph and worker timelines. Its cross-GPU dependency-chain bounds are about 160–164 ms. Adding the observed fixed-worker FIFO order raises those bounds by about 11–12 ms. That shows extra ordering constraints from fixed queues; it does not establish an 11–12 ms recoverable speedup.

Much polling happens while producers or their prerequisites are unfinished. A scheduling policy can give ready work an available worker, but cannot remove required calculations. Local readiness is bracketed by producer signaling ranges, so ready-to-start and detection intervals include uncertainty and profiler/runtime costs. Remote communication and signaling are not fully separated. Instrumented spans around 221–223 ms must not be compared directly with uninstrumented invocation times near 155 ms.

Keep the 100-worker / 8-scheduler reference as the performance baseline. The 106-worker candidate remains available for experiments; its small timing difference is not a confirmed improvement.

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

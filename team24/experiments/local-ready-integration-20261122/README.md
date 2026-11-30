# Local-readiness fix: implemented and verified on the measured workload

A reduction waited for three remote contributions but had no guarantee that its own GPU’s producer had finished. Dynamic role switching exposed this missing ordering. Captures identified producer 98 and reduction 354: producer output and remote contributions matched FIFO, but the reduction’s local input and output differed.

The runtime now checks the local producer’s completion counter for the task’s iteration before the existing remote wait. FIFO ordering and compute kernels are unchanged. The observed failure does not require an extra communication buffer to fix.

## Verification

Diagnostic job `61514979` reproduced intermediate corruption with the check disabled. With it enabled, two single-buffer dynamic processes and a two-buffer process each passed six invocations, with no captured stage fingerprint differences. See [diagnostic results](../dynamic-local-ready-20261117/README.md).

Normal-execution job `61812020` completed successfully in 4:02 on four A100 GPUs. It used Qwen3-8B, batch 1, the same formatted 115-token prompt, three generated tokens, 100 logical workers, 108 physical CTAs, and one communication buffer.

- FIFO: 22 successful calls, including two warmups and 20 measured calls.
- Dynamic: **44 successful calls** across two fresh processes, including four warmups and 40 measured calls.
- All generated tokens matched the reference `[151667, 198, 32313]`.
- Captured final logits, RMSNorm, attention-reduction and MLP outputs matched FIFO element-for-element on the compared active row in every call.
- Partial-argmax checks, completion counters and final reduction consistency checks passed.

The in-kernel ledger, descriptor guards and stage fingerprints were removed for this test. Final tensors were copied on the host after timing. These checks establish the reproduced failure is fixed on this workload; other models, prompts, batch sizes and GPU counts remain unevaluated. The 96-worker LM-head tail issue identified earlier is separate; this run uses aligned 100-worker tiles.

## Latency

Both FIFO and dynamic have the readiness fix; the incorrect old dynamic build is not a timing baseline. Each process has two warmups plus 20 measured invocations. Reported latency is the median of the per-invocation maximum CUDA-event duration across four ranks. Host tensor copies occur after these timers. These are invocation measurements, not a scheduler-overhead attribution.

| Configuration | Median latency | Difference from FIFO |
|---|---:|---:|
| FIFO + readiness fix | 155.792 ms | +0.00% |
| Dynamic + fix fresh compile | 166.081 ms | +6.60% |
| Dynamic + fix fresh-process reuse | 166.471 ms | +6.85% |

The corrected dynamic policy is slower in this comparison. Correctness is restored, but this implementation has not demonstrated a speedup. Timing attribution with the assigned SM profiler is a separate next experiment.

![Latency comparison](latency-comparison.png)

## Code changed

- `work/mirage/include/mirage/persistent_kernel/persistent_kernel.cuh`: validate and build a local producer-event map, wait before reductions, and free the map.
- `runtime_header.h`: optional map pointer. Storage is approximately 234 KiB/GPU for the measured graph; it stores dependency IDs, not tensor copies.
- `python/mirage/mpk/persistent_kernel.py`: dynamic modes enable the check by default; `MPK_LOCAL_REDUCE_READY=1` enables matched FIFO controls. Metadata prevents loading incompatible old kernels. The explicit override `0` supports reproducing old experiments.
- `tests/check_local_reduce_ready.py`: actual defaults/overrides and cache validation regression. Existing CPU lending checks also pass; Python compilation and diff checks pass.

The working source also rejects metadata-free cached kernels when guarded execution is requested and normal validation is enabled. That additional Python-only rejection branch was added after the GPU source snapshot; it does not change the tested GPU code.

## Evidence and exact commands

- `local-readiness.patch`: this fix isolated from earlier project modifications.
- `run-integration.sh`: exact GPU commands, three MPI processes, warmups and repetition counts.
- `latency-trials.csv`, `latency-summary.json`: all measured timing samples and summaries.
- `bare-fix-analysis.json`: every rank/trial correctness check.
- `integration-evidence.tar.gz`: raw trial logs, output records, compiled metadata, executed source overlay and analysis.
- `before-integration.tar.gz`: source backup before this fix.

Full generated CUDA, compiled kernels and final-tensor binary snapshots remain at `/pscratch/sd/r/rb895/team24-mpk/runs/local-ready-integration-20261122-13`. `source-overlay.tar.gz` is the frozen GPU-tested source overlay, before host-only snapshot registration.

Local checks:

```sh
python3 work/mirage/tests/check_local_reduce_ready.py
python3 work/mirage/tests/check_runtime_alternatives.py
python3 -m py_compile work/mirage/python/mirage/mpk/persistent_kernel.py
git -C work/mirage diff --check
```

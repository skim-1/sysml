# First MPK baseline and trace

Completed on Perlmutter with one A100 40 GB, Qwen3-8B, one request.
Prompt has 36 tokens. The deliberately short test generated three tokens.
Both runs produced token IDs [151667, 198, 32313].
This checks agreement with and without instrumentation. Independent reference-model correctness remains unverified.

| Measurement | Result |
|---|---:|
| Baseline GPU elapsed, prefill plus decode | 98.082 ms |
| Profiled GPU elapsed, prefill plus decode | 99.644 ms |
| Observed trace span | 99.479 ms |
| Sum of worker compute durations / 96 workers | 68.853 ms |
| Gap over observed trace window | 30.625 ms |
| Worker compute occupancy over trace window | 69.2% |

One run per configuration, including first-use effects. These are preliminary observations.
The gap includes dependency and scheduling effects and is not yet causally attributed.
The demo's original latency_ms_per_token divides by prompt plus generated tokens.
Use gpu_elapsed_ms for the elapsed times above.

## Files
- profile.perfetto-trace — open at https://ui.perfetto.dev
- profile.csv — paired events from the instrumented run, timestamps in nanoseconds
- worker-timeline.svg — compute intervals across the 96 worker blocks
- baseline.json and profiled.json — output IDs and timings
- baseline.log and profiled.log — final successful run logs
- session.log — complete attempt history, including resolved errors
- run.sh — remote execution script
- compatibility-and-profiler.patch — exact changes against the pinned source revision
- environment.txt — installed Python packages

## Source and instrumentation
Pinned Mirage revision 4d09bbadc465b50e9bc014095305c76d804da421.
This execution uses separate cooperating worker and scheduler kernels.
The 48 scheduler warps occupy 12 blocks. Only the first scheduler warp per block is traced.
Workers use lanes 0–95 and scheduler blocks use lanes 96–107.
The trace is from MPK's built-in recorder. Separate sm-profiler integration is still pending.

Fixes applied
- Guard the optional float8_e8m0fnu dtype for PyTorch 2.6.
- Select GCC 13 explicitly for runtime CUDA compilation through NVCC_PREPEND_FLAGS.
- Give worker and scheduler grids non-overlapping trace storage and a common header.
- Expand the trace buffer to 16 MiB for this short complete workload.
- Keep offline profiling's completion condition consistent with normal inference.
- Move CPU trace export outside the CUDA timing interval.

The recorder still has a finite buffer and a 32-bit timer. Longer experiments need
explicit overflow protection and timer handling. The CSV exporter accepted all
BEGIN/END pairs in this run. Analysis also checked for overlapping compute events.

Remote project /pscratch/sd/r/rb895/team24-mpk
Remote results /pscratch/sd/r/rb895/team24-mpk/runs/first-run
The GPU allocation has been released.

# Local dependency-poll scope: no confirmed improvement

Job `61817099` completed successfully. Replacing system-scope acquire loads with GPU-scope acquire loads for ordinary same-GPU dependency counters did not establish a repeatable latency improvement. Acquire ordering and the compiler memory clobber remain; NVSHMEM waits and the reduction's local-input guard retain their existing paths.

This was a FIFO, offline, single-request experiment on Qwen3-8B, four A100s, a formatted 115-token prompt, three generated tokens, 100 workers, eight scheduler blocks, 100 head partitions and two communication buffers. Attention and GEMM code are unchanged. The graph check found 25,337 ordinary local-dependent tasks and 4,608 NVSHMEM-dependent tasks per rank; the checked local events have the expected same-GPU producers.

GPU scope covers threads on the same device; system scope also covers host and other devices. That supports the scope hypothesis, not a performance claim. See [NVIDIA's PTX scope definitions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#scope).

Each process used 10 warmups and 30 measured invocations. A sample is the maximum CUDA-event duration across four ranks. Final tensor copies occur after timing. Screening measured 155.266 ms for the reference and 156.162 ms for the scope candidate. We then ran four independent processes per configuration, interleaved in balanced adjacent pairs.

| Holdout | Process medians, ms | Median of process medians |
|---|---|---:|
| Reference | 158.366, 156.318, 156.128, 154.963 | 156.223 |
| GPU-scope polling | 155.494, 157.101, 156.266, 155.278 | 155.880 |

The 0.343 ms median difference, about 0.22%, is small compared with the overlapping process variation. It does not establish that the polling scope is a useful optimization. The prototype remains isolated; the main runtime's polling scope was not changed.

All 1,608 captured rank-trial checks, including the two assigned-profiler invocations, passed the token, counter, partial-argmax, reduction-consistency and compared final active-row tensor checks. This is agreement with the measured FIFO reference, not independent full-model verification against PyTorch.

`run-confirm.sh` contains the exact submitted commands. `add-gpu-local-poll.py` contains the prototype; configuration and compiled-cache compatibility checks passed. `latency-summary.json`, `correctness-analysis.json`, `confirmation-summary.json` and `profile-accounting.json` contain the numbers. `compact-evidence.tar.gz` retains raw per-rank trials, logs and sampled timelines. Full profiler CSV/native JSON and tensor snapshots remain in `/pscratch/sd/r/rb895/team24-mpk/runs/local-scope-confirmation-20261122-19`.

# Next mechanism: physical placement of readiness counters

The previous results are retained as negative outcomes. Argument passing52 regressed by1.271ms,95%benefit interval[-1.945,-0.596]ms. Study48 selected stable-root queues for confirmation;its0.397ms mean benefit has an interval[-0.191,+0.984]ms,so no reliable gain. Direct streams were slower in their three screening processes and have no fresh-pair win.

This experiment keeps original FIFO,graph,100workers/8schedulerblocks,tensor math,tiles,2communicationbuffers,local-reduction guard and memory ordering. It changes only where logical event counters live in memory. No new attention or GEMM implementation is proposed.

NVIDIA's [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) describes L2 atomic operations and32-byte sectors. Its [compute triage guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/) discusses atomic contention at nearby addresses. These motivate a hypothesis;we have not measured an L2 throughput bottleneck in MPK.

Proposed variants:

| Mode | Physical counter indexing | Counter bytes for11,338events |
|---:|---|---:|
| 0 | Contiguous,original | 90,704 |
| 1 | Swap low4-bit nibbles within256-counter blocks | 92,160 |
| 2 | One counter per32bytes | 362,816 |
| 3 | One counter per128bytes | 1,451,264 |

Modes2/3separate distinct counters into distinct32-byte sectors for any8-byte-aligned base. They do not remove collisions between producers of the SAMEevent. Shuffling preserves a compact allocation and changes which counters share sectors. Larger footprint and additional indexing may cost more than they save.

A read-only audit counts overlap of recorded signaling ISSUE ranges for different counters sharing a32-byte sector. Because the counter baseaddress was not captured,it evaluates allfour8-byte-aligned offsets. Timer overlap is not atomic execution/commit overlap and does not prove hardware contention or recoverable latency.

Implementation plan: an8-byte,trivially-copyable array view handles indexing,so existing generated NVSHMEM signaling and worker counter accesses use the same mapping without changing121tensor-task source files or event IDs. Allocate the mapped counter capacity and export diagnostic counters back in logical order after timing. Verify CPUbijection/bounds and layout properties,allCUDApreflights,actual compiled layout/capacity witnesses,and exact tensor/counter checks before performance comparisons.

No GPU test launched yet. If generated code remains suitable,test3separate screens per variant,then12freshpaired processes against the unchanged incumbent. Any positive result needs independent allocation55with exact cachedlibraries before accepting a gain. Negative results are an acceptable outcome.

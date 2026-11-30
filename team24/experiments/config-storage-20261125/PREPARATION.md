# Runtime configuration storage: prepared experiment

CPU-only CUDA preflight passed for four modes. Grid-only generates the same persistent-kernel instruction stream as control. Both changes generate the same stream as byref. Only byref is retained for GPU testing. No speedup is established.

Byref changes RuntimeConfig helper parameters to const references. It adds eight static instructions to this entry and does not change registers (255), stack (896 bytes), shared memory (2,288 bytes), or local-memory declaration (0). The original copy-elimination hypothesis is not established; execution timing will determine any benefit.

All 17 prepared source hashes agree locally and remotely; the parent is unchanged. All 121 task implementation files are byte-identical. The fixed four-A100 long-prompt workload, FIFO order, 100 workers/8 scheduler CTAs and model computation are preserved. GPU launch must wait for study 36 release; a positive result takes priority for replication.

GPU testing is deferred in favor of descriptor caching because no configuration-copy reduction was established in the generated code. This is a prioritization decision, not a measured negative latency result.

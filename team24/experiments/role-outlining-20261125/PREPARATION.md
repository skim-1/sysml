# Role outlining: CPU preparation

This tests function boundaries in the in-kernel runtime, preserving the original entry policy and all task math. It does not claim a measured instruction-cache bottleneck.

With zero lenders, valid launch size is workers + scheduler blocks. The lender branch requires blockIdx.x to be at least that same launch size, so valid blocks cannot take it. Its force-inlined worker implementation nevertheless appears in the generated persistent entry. The candidate moves this cold helper into a separate device function. A second mask outlines the permanent scheduler helper; its function call occurs once for a scheduler block's lifetime, not once per dispatched task. Both forms are also tested together.

[NVIDIA CUDA12.9 function qualifiers](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#noinline-and-forceinline) describe no-inline as a compiler hint. We therefore inspect actual generated symbols and instruction streams. [NVIDIA's compilation guidance](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compile-time.html#avoid-excessive-forceinline-functions) discusses code growth from excessive forced inlining; it does not establish a runtime speedup for MPK.

CPU scope/cache tests pass. CUDA preflight is running. No GPU result exists for this candidate. A previous static-entry variant is compiled as a diagnostic only; it is not counted as a new GPU candidate.

Tensor task sources, descriptors, runtime config layout, FIFO order, worker mapping, atomics, acquire/release scopes, NVSHMEM calls and GPU buffer sizes are unchanged. All trials must pass the same numerical checks as the incumbent. GPU testing waits for study39and any required positive-result replication.

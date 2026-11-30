**Stopped at the user’s request. The twelve-pair confirmation is incomplete; no performance conclusion is claimed. Raw completed runs remain on Perlmutter. Do not resume automatically.**

# Acquire after readiness — prototype

The original local wait performs an acquire read on every check. In the actual compiled loop, each check contains CCTL.IVALL. This experiment keeps the first acquire fast path, uses relaxed system-scope64-bit reads while blocked, then requires a successful confirming acquire before the existing CTA barrier and compute. Relaxed reads never authorize computation. Requested failed-read sleeps and ordinary successful-read sleep are retained.

Mode0 is the original loop;mode1 changes ordinary local dependency waits;mode2 also changes the separate local-reduction guard. Remote NVSHMEM waits, release updates, counter width, FIFO order, GPU allocations, tensor arithmetic and task tiles are unchanged. Only mpk_atoms.cuh,persistent_kernel.cuh and Python mode/cache metadata change;all121tensor-taskfiles are unchanged.

CPU mode/cache/source checks pass. All three full CUDA preflights and generated-loop/confirmation-path inspections passed. Before model tests, a separate concurrent publication test passed on all four GPUs:100 producer blocks,one consumer,1000 rounds for each of four original/deferred wait forms. It checks payload visibility after the wait and barrier. This is a correctness diagnostic,not performance evidence.

Same Qwen3-8B TP4/115-token/3-generation/17-pass workload,100workers/8schedulerblocks. Eligible variants receive three screening processes;12fresh paired processes follow,excluding screens. Any positive first interval requires an independent allocation using exact cached libraries. All 1,760 model checks through screening passed. Screening selected mode2, and12freshpairs are running asGPUjob62010907 on nid200488. No speedup is claimed.

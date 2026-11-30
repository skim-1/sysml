# Code map

There are 32 distinct MPK implementation/test/documentation paths in the audited
changes: eight modified original files, sixteen added implementation files, and
eight added tests/test documents. Repeated experimental copies edit the same
logical paths. Some helpers are retained only with their historical experiment.

The root runtime is the saved confirmed FIFO experiment. Earlier local edits
and their original tests are in [local-worktree](../local-worktree/).
Do not merge every archived prototype into the root.

| Logical file | Audit classification | Location |
| --- | --- | --- |
| [demo/qwen3/demo.py](../../demo/qwen3/demo.py) | modified original in local Git checkout | Root confirmed version; tests adapted for this snapshot |
| [include/mirage/persistent_kernel/mpk_atoms.cuh](../../include/mirage/persistent_kernel/mpk_atoms.cuh) | modified original in local Git checkout | Root confirmed version; tests adapted for this snapshot |
| [include/mirage/persistent_kernel/persistent_kernel.cuh](../../include/mirage/persistent_kernel/persistent_kernel.cuh) | modified original in local Git checkout | Root confirmed version; tests adapted for this snapshot |
| [include/mirage/persistent_kernel/profiler.h](../../include/mirage/persistent_kernel/profiler.h) | modified original in local Git checkout | Root confirmed version; tests adapted for this snapshot |
| [include/mirage/persistent_kernel/runtime_header.h](../../include/mirage/persistent_kernel/runtime_header.h) | modified original in local Git checkout | Root confirmed version; tests adapted for this snapshot |
| [python/mirage/_cython/core.pyx](../../python/mirage/_cython/core.pyx) | modified original in local Git checkout | Root confirmed version; tests adapted for this snapshot |
| [python/mirage/mpk/persistent_kernel.py](../../python/mirage/mpk/persistent_kernel.py) | modified original in local Git checkout | Root confirmed version; tests adapted for this snapshot |
| [python/mirage/mpk/profiler_persistent.py](../../python/mirage/mpk/profiler_persistent.py) | modified original in local Git checkout | Root confirmed version; tests adapted for this snapshot |
| [demo/qwen3/assigned_sm_adapter.py](../../demo/qwen3/assigned_sm_adapter.py) | added implementation in local checkout | Root confirmed version; tests adapted for this snapshot |
| [include/mirage/persistent_kernel/assigned_sm_hooks.cuh](../../include/mirage/persistent_kernel/assigned_sm_hooks.cuh) | added implementation in local checkout | Root confirmed version; tests adapted for this snapshot |
| [include/mirage/persistent_kernel/dynamic_roles.cuh](../../include/mirage/persistent_kernel/dynamic_roles.cuh) | added implementation in local checkout | Root confirmed version; tests adapted for this snapshot |
| [include/mirage/persistent_kernel/queue_policy.h](../../include/mirage/persistent_kernel/queue_policy.h) | added implementation in local checkout | Root confirmed version; tests adapted for this snapshot |
| [python/mirage/mpk/dispatch_order.py](../../python/mirage/mpk/dispatch_order.py) | added implementation in local checkout | Root confirmed version; tests adapted for this snapshot |
| [include/mirage/persistent_kernel/chunked_lending.cuh](../../include/mirage/persistent_kernel/chunked_lending.cuh) | added historical implementation in executed-source snapshot | Root confirmed version; tests adapted for this snapshot |
| [include/mirage/persistent_kernel/cooperative_dispatch.cuh](../../team24/experiments/warp-dispatch-20261124/executed-source/include/mirage/persistent_kernel/cooperative_dispatch.cuh) | added historical implementation in executed-source snapshot | Separate historical experiment |
| [include/mirage/persistent_kernel/cooperative_dispatch_math.h](../../team24/experiments/warp-dispatch-20261124/executed-source/include/mirage/persistent_kernel/cooperative_dispatch_math.h) | added historical implementation in executed-source snapshot | Separate historical experiment |
| [include/mirage/persistent_kernel/counter_layout.h](../../team24/experiments/counter-layout-20261125/executed-source/include/mirage/persistent_kernel/counter_layout.h) | added historical implementation in executed-source snapshot | Separate historical experiment |
| [include/mirage/persistent_kernel/global_event_ops.cuh](../../team24/experiments/global-event-ops-20261125/executed-source/include/mirage/persistent_kernel/global_event_ops.cuh) | added historical implementation in executed-source snapshot | Separate historical experiment |
| [include/mirage/persistent_kernel/local_counter_width.h](../../team24/experiments/local-counter-width-20261125/executed-source/include/mirage/persistent_kernel/local_counter_width.h) | added historical implementation in executed-source snapshot | Separate historical experiment |
| [include/mirage/persistent_kernel/poll_backoff.h](../../team24/experiments/poll-backoff-20261125/executed-source/include/mirage/persistent_kernel/poll_backoff.h) | added historical implementation in executed-source snapshot | Separate historical experiment |
| [include/mirage/persistent_kernel/queue_ring_index.h](../../team24/experiments/ring-index-20261124/executed-source/include/mirage/persistent_kernel/queue_ring_index.h) | added historical implementation in executed-source snapshot | Separate historical experiment |
| [include/mirage/persistent_kernel/single_store_proof.h](../../team24/experiments/single-store-20261124/executed-source/include/mirage/persistent_kernel/single_store_proof.h) | added historical implementation in executed-source snapshot | Separate historical experiment |
| [include/mirage/persistent_kernel/static_worker_stream.h](../../team24/experiments/static-streams-20261125/executed-source/include/mirage/persistent_kernel/static_worker_stream.h) | added historical implementation in executed-source snapshot | Separate historical experiment |
| [include/mirage/persistent_kernel/unified_lending.cuh](../../include/mirage/persistent_kernel/unified_lending.cuh) | added historical implementation in executed-source snapshot | Root confirmed version; tests adapted for this snapshot |
| [tests/QUEUE_POLICY.md](../../tests/QUEUE_POLICY.md) | added test or test documentation | Root confirmed version; tests adapted for this snapshot |
| [tests/check_dispatch_order.py](../../tests/check_dispatch_order.py) | added test or test documentation | Root confirmed version; tests adapted for this snapshot |
| [tests/check_fixed_head_partitions.py](../../tests/check_fixed_head_partitions.py) | added test or test documentation | Root confirmed version; tests adapted for this snapshot |
| [tests/check_local_reduce_ready.py](../../tests/check_local_reduce_ready.py) | added test or test documentation | Root confirmed version; tests adapted for this snapshot |
| [tests/check_queue_policy.py](../../tests/check_queue_policy.py) | added test or test documentation | Root confirmed version; tests adapted for this snapshot |
| [tests/check_runtime_alternatives.py](../../tests/check_runtime_alternatives.py) | added test or test documentation | Root confirmed version; tests adapted for this snapshot |
| [tests/queue_policy_test.cc](../../tests/queue_policy_test.cc) | added test or test documentation | Root confirmed version; tests adapted for this snapshot |
| [tests/run_queue_policy_smoke.sh](../../tests/run_queue_policy_smoke.sh) | added test or test documentation | Root confirmed version; tests adapted for this snapshot |

The assigned SM-profiler library itself was not modified. The integration adds
MPK hooks and a Python adapter. Compiled generated CUDA, libraries, weights and
large raw evidence are outside the repository; see [the data guide](RUN_AND_ANALYZE.md).

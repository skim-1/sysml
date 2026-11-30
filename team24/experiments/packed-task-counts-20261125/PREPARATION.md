# Packed immutable task counts: ready for GPU validation

CPU helper/cache tests and four full-model CUDA preflights pass. Three variants survive instruction-stream deduplication: dependency count, trigger count and both. None has been GPU-tested yet.

Each prefetched128-byte task descriptor carries two immutable8-bit counts in the same32-bit word as a narrowed16-bit variant. Compile assertions preserve descriptor alignment and later offsets. Host checks validate all event/variant ranges, event ownership and index rules, and per-task roundtrips. Counts remain multiplied by the task epoch exactly as before. Counters themselves remain64-bit and retain the existing atomics, acquire/release scope and NVSHMEM operations.

Static entry instruction counts are21,288control;21,272dependency;21,280trigger;21,272both. All four use255registers,896stackbytes and2,288staticsharedbytes. Equal instruction counts for dependency/both do not mean equal code; their instruction hashes differ. Static counts are not executed-work counts or speedups.

All17local/remote source hashes agree; parent34 is unchanged. Three files change: runtime_header.h, persistent_kernel.cuh and Python persistent_kernel.py. All121files under the task implementation directory are unchanged. A literal source audit finds no TaskDesc variant address-taking/offsetof pattern in424files, but actual numerical validation is still required.

A failed CPU compile caught host use of device-only event-ID helpers. Host checks now use the same bit encoding directly; the failure log is retained. No GPU used the failed source.

After study36 finishes and releases its allocation, a positive36paired interval takes priority for independent replication. Otherwise test39on the identical four-A100 long-prompt workload: three process screens per variant,12freshcounterbalancedpairs, and separate assignedSMprofiler captures. Expected6,168rank/trial checks. Only a positive fresh result plus positive independent-allocation replication establishes a new gain.

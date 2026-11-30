# Static worker streams: protocol under review

An isolated prototype is implemented and in CUDA compile checks. No GPU test or speedup result yet.

The row-strided task plan matches the existing **stable-root** FIFO assignment for 119 epochs. It does not match the current rotating-root incumbent, so a stable-root-only control is required.

The graph-end event is not an all-task completion fence: its ancestry misses 1,395 ordinary tasks across the four GPUs. A replacement must retain per-worker task order through iteration changes and shutdown. Returning as soon as the end counter changes would be wrong.

Two possible protocols remain to compare before implementation:

1. Conservative: drain every worker before advancing. Explicitly safe for completion, but adds a per-iteration rendezvous absent from the incumbent and may reduce overlap.
2. Order-preserving: each worker completes its entire current local stream before considering the next root or stop marker. The assigned root worker (worker 0 initially, then worker 37 in the audited graph) prepares the next batch only after finishing its previous stream and acquiring that epoch's existing END counter. It publishes the original BEGIN/root completion. A separate release/acquire stop-epoch value is considered only at a local stream boundary. This can preserve the existing FIFO lifetime ordering without a new all-worker barrier, but needs an explicit control-event replay audit and numerical validation. Earlier batch preparation in the original scheduler and concurrent remote accesses require review; monotone task IDs alone do not prove safety.

Keep the physical 108-block launch unchanged, with the eight scheduler slots returning, so tensor helpers see the same grid dimensions. Retain ordinary counter acquisition, remote NVSHMEM waits, local-reduction readiness guard, task execution and signaling. Do not omit tasks merely because they are outside END ancestry. Do not reuse task buffers or reset completion counters early.

Potential benefit is removal of descriptor queue publication/loading and scheduler event handling. The measured queue phase is small and instrumentation affects it; no speedup is predicted. The full17-epoch queue replay, including BEGIN and logical termination, matches the existing stable-root worker ordering. GPU numerical and trace checks remain required. This remains a later candidate while the scheduler-argument test runs.

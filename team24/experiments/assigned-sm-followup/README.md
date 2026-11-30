# Team 24: midpoint follow-up

Scope: one dense model (Qwen3-8B), batch 1, one A100. Two prompt lengths.
The second dense model and 4-GPU experiments are planned after November 9.

The assigned `leepoly/sm-profiler` library remains unchanged. In MPK call sites,
event 2 now ends after thread 0 finishes dependency polling. New event 30
brackets the existing block barrier from thread 0's arrival until return.
Other threads may have waited at that barrier while thread 0 polled; that time
belongs to the preceding block-level polling category and is not counted twice.
Polling includes counter checks and loop work, including checks that immediately
find readiness. This is not a pure hardware-stall measurement.

Each workload has one warmup and five measured trials per mode (baseline and
instrumented), on the same GPU. Every measured profiler buffer is copied to
CPU after CUDA-event timing and before reset; decoding/export happens after
all measured trials. Each trial has CSV and validation output. The last also
has native assigned-profiler JSON and combined Perfetto JSON. CPU copies and
export are outside the invocation timing, but can affect inter-trial conditions.

Prediction recorded before inspecting new detailed results: a longer prompt
requires more chunked graph executions and more total work/wait time. The
8-token graph capacity and head count are fixed, so a longer prompt does not
necessarily increase tile count *per graph execution*. Attention duration and
waiting normalized per graph execution must be measured, rather than assumed.

`analyze_trial.py` is the fixed-queue reconstruction extended to arbitrary
iteration counts and separate polling/barrier phases. It validates task types,
counts, FIFO order, producer counts, predecessor timestamps and sequential
executions. It computes per-trial work and chain bounds, readiness brackets,
global ready/blocked coexistence, and *same-worker* head-of-line candidates.
No directly logged task identity or exact counter-release timestamp is invented.

The residual is split into outside worker lifetimes, startup, exit, and gaps
between recorded phases. Transition gaps contain runtime bookkeeping *and*
profiler overhead; naming those intervals is not a causal classification of
all previously unclassified time. All normalized categories sum to the recorded
actor span and all worker phases must be disjoint.

The earlier 5.765280 ms is a union of elapsed WALL-TIME intervals, not worker
milliseconds. It overlaps the same execution used for the 8.153248 ms chain-
bound gap. These quantities cannot be added or subtracted to derive a speedup.
The coexistence statistic excludes uncertain readiness intervals, and changing
the schedule can change future readiness and criticality. It is therefore not
a rigorous upper bound on a ready-first or stealing speedup. Even an idealized
removal of frozen observed windows does not establish a realizable gain.
The 1.888-us median old window makes switching overhead a material concern;
we have not implemented or measured that policy's switching cost.

Proposed policy: bounded look-ahead within a worker's fixed queue, skipping an
unready head only when a later task is ready. This targets same-queue head
blocking more narrowly than cross-worker stealing. It is a hypothesis, not an
observed mechanism unless the same-queue test finds candidates. The earlier
trace had zero confirmed same-queue intersections; global coexistence alone
cannot justify a positive expected gain from skipping the head.

The instrumented measured-duration chain bound is not a prediction for an
uninstrumented invocation, and its residual is not pure scheduler overhead.

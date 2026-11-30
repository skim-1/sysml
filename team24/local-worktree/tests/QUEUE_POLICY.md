# Experimental ready bitmap and producer-priority policy

Status (November 16, 2026): compiled and tested on one Perlmutter A100.
All three policies matched generated tokens across five measured trials.
The combined policy was 18.15% slower than FIFO in this short-prompt smoke test.
Full numerical validation and multi-GPU policy tests remain pending.

Follow-up with 115 input tokens: FIFO 246.523 ms versus combined policy
288.992 ms (+17.23%), with matching generated tokens across all measured trials.
The policy was unchanged. A longer prompt did not remove this regression.

| Uninstrumented policy | Mean invocation latency (ms) | Change from FIFO |
| --- | ---: | ---: |
| FIFO | 98.334 | baseline |
| Ready-first + cached bitmap | 115.348 | +17.30% |
| Ready-first + cached bitmap + producer priority | 116.180 | +18.15% |

Scope: Qwen3-8B, one A100-SXM4-40GB, batch 1, 36 input tokens and three generated
tokens. Five consecutive measured trials followed one warm-up, with one build
per policy in a shared-GPU allocation. This does not establish behavior on
longer prompts, other models, or four GPUs. Jobs 61425109 and 61425320 completed
with exit code 0.

The assigned SM profiler recorded five traces each for FIFO and the combined
policy. All 10 traces passed capacity, worker-lifetime, and phase nonoverlap
checks. Mean polling plus selection/wait was 33.359 versus 55.012 ms/worker;
selection itself includes necessary input waiting and cannot be interpreted as
pure scanning cost. Instrumented compute time was 68.716 versus 65.461
ms/worker, and actor span was 107.101 versus 126.653 ms. These are instrumented
time-accounting observations, separate from the uninstrumented latency table.

## Producer-published local bitmap follow-up

A fourth option, `--queue-policy published_bitmap`, now publishes a local event
bit from the final producer for each graph pass. Remote dependencies retain the
existing NVSHMEM/counter path, and the selected task retains its acquire check.
This version supports one offline request. It passed generated-token checks on
one and four A100s, but the four-GPU pilot was 27.15% slower than FIFO.

Static scheduler-block sweeps and repeated resource comparisons are also available
through `--scheduler-blocks`, `--worker-blocks`, and `--load-compiled`. They are
not dynamic SM role switching. The full experiment is documented in the workspace
report `outputs/scheduling-alternatives-20261116/README.md`.

## What changes

The existing scheduler still assigns tasks round-robin. Each worker can now
select from its existing descriptor buffer rather than always blocking on the
first descriptor. Ownership stays with that worker; this is not work stealing.

Four independently compiled options are available through the Qwen3 demo:

| `--queue-policy` | Worker selection |
| --- | --- |
| `fifo` | Existing queue order; experimental selection path compiled out |
| `ready` | Earliest eligible ready task in the buffered window |
| `ready_priority` | Eligible ready task with highest local downstream priority |
| `published_bitmap` | FIFO-head fast path, then earliest ready candidate; producer-published local event bits |

FIFO remains the default. Policy metadata prevents loading a FIFO binary when
requesting another policy. Use separate output directories for each build.

Each worker has a pending bitmap and a ready bitmap. A bit refers to one buffered
task slot, not an SM or an entire graph. Completed slots are cleared; blocked
slots stay pending. A ready bit is retained until that task executes or the
buffer drains. The capacity is computed from the existing shared-memory budget,
with a maximum of 16 slots; it is not guaranteed to be 16 on every configuration.
The implementation reserves 16 additional bytes within that budget.

For `ready` and `ready_priority`, this is a **readiness cache**, not the producer-published readiness bitmap
suggested in the brief. Unknown/blocked eligible slots still require counter
checks on each selection pass. Cached ready slots avoid repeated eligibility
checks, but the original selected-task dependency wait and block barrier remain
for memory visibility. There is no claim that readiness scanning was eliminated.

NVSHMEM dependencies use a nonblocking signal fetch to decide eligibility and
retain the original signal wait before execution. Reference:
https://docs.nvidia.com/nvshmem/api/latest/gen/api/signal.html

Control tasks are fences, and a task cannot overtake an iteration boundary.
Selection only sees the current descriptor buffer, not later queue entries or
the worker's other input queue. There is no refill until the buffer drains.

## Priority definition

Initialization computes the longest remaining local dependency chain, measured
in numbers of tasks. Tasks with larger values win; ties retain buffer order.
An event-node DAG avoids expanding every producer/consumer pair.

This is an unweighted local heuristic. Remote dependencies and graph-control
events are omitted from priority calculation, but runtime readiness checks are
preserved. It is not a global critical-path policy or a measured-time estimate.
The saved one-GPU graphs have a maximum local rank of 293; the four-GPU graphs
have rank 6 because communication breaks the local dependency chains. Thus the
heuristic's usefulness across GPUs remains particularly uncertain.

## Files

- `include/mirage/persistent_kernel/queue_policy.h`: bitmap selection, fences,
  and host-side DAG priorities.
- `include/mirage/persistent_kernel/persistent_kernel.cuh`: worker selection,
  dependency eligibility checks, and priority allocation/free.
- `include/mirage/persistent_kernel/runtime_header.h`: optional priority pointer.
- `python/mirage/mpk/persistent_kernel.py`: compile flag and binary metadata.
- `demo/qwen3/demo.py`: CLI option and output policy label.
- `demo/qwen3/assigned_sm_adapter.py`: assigned-profiler event label.
- `tests/queue_policy_test.cc`, `tests/check_queue_policy.py`: CPU validation.
- `tests/run_queue_policy_smoke.sh`: prepared one-GPU comparison, not yet run.

No task-graph transpiler edit was needed: priorities are built from the existing
host task descriptors during runtime initialization.

## Profiling interpretation

The assigned SM-profiler library is unchanged. Worker event 7 records
`worker_ready_bitmap_selection`, including time waiting for any eligible slot
to become ready. Scheduler event 7 retains `scheduler_prepare_batch`; the two
actors use separate buffers. IDs stay within the library's 0..31 limit.

Selection time combines readiness checks, selection work, and waiting/backoff;
it is **not** pure scheduler overhead. Comparing the old dependency-poll category
alone would hide waiting that moved into selection. New analyses must include
this phase explicitly. The results above summarize the first GPU measurements.

## Checks actually run

From the checkout root:

```bash
python3 tests/check_queue_policy.py \
  --graphs /PATH/TO/outputs/trace-attribution-20261109/graphs \
  --report /PATH/TO/validation.json
python3 -m py_compile python/mirage/mpk/persistent_kernel.py \
  demo/qwen3/demo.py demo/qwen3/assigned_sm_adapter.py
bash -n tests/run_queue_policy_smoke.sh
git diff --check
```

Passed: CPU selection/fence checks, fan-in/fan-out priorities, cycle rejection,
5,000 randomized bitmap trials, all 10 saved task graphs against an independent
priority implementation, compile-flag checks, metadata mismatch rejection, and
profiler ID/label checks. C++ checks used undefined-behavior sanitization.
AddressSanitizer could not initialize in this Mac environment; it did not run.
These checks do not validate GPU synchronization, NVSHMEM, or numerical outputs.

## Repeat the GPU smoke test

After activating the existing Perlmutter environment **inside an allocated GPU
node**, point `MIRAGE_HOME` and `PYTHONPATH` at this modified checkout. Then run:

```bash
# A new directory is required; the script refuses to overwrite results.
bash "$MIRAGE_HOME/tests/run_queue_policy_smoke.sh" \
  "$PSCRATCH/team24-mpk/runs/queue-policy-smoke-NEW"
```

This compiles each policy separately, applies a timeout, checks the short-prompt
token outputs across five measured trials, and saves each latency trial. It is
a smoke test, not full numerical correctness or statistically robust speedup
evidence. Follow it with tensor/logit comparisons against the baseline/reference,
longer prompts, more iterations, repeated runs, and four-GPU tests. Validate
task execution counts and completion/deadlock behavior on GPU as well.

Before interpreting performance, compare identical non-instrumented builds and
workloads, with the same worker count and compiler settings. Then collect assigned
SM-profiler traces separately and account for the added selection phase.

A true producer-published event bitmap remains a separate next step: define its
iteration/epoch lifecycle and producer publication ordering, handle remote signals,
and validate it independently before claiming it replaces counter scanning.

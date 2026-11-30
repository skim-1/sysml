# Running the project and understanding the analysis

Use [the setup guide](SETUP_PERLMUTTER.md) first. Commands marked adapted are
examples for this checkout, not additional experiments run during publication.
Performance claims below come from the saved historical evidence.

## 1 Choose the source and workload

The root runtime is the confirmed FIFO implementation snapshot. Its fifteen
files match the hashes in [`package-manifest.json`](../package-manifest.json).
Alternative source copies live in individual experiment directories.

| Setting | Confirmed comparison |
| --- | --- |
| Model | Dense Qwen/Qwen3-8B |
| Parallelism | Tensor parallelism over four A100s on one NVLink node |
| Batch size | One request |
| Raw prompt | `"Explain how a GPU executes tasks. "` repeated twelve times |
| Formatted input | 115 tokens |
| Requested output | Three tokens |
| Graph passes | Seventeen, with capacity for eight tokens per chunk |
| Resources | 100 worker blocks, eight scheduler CTAs, 100 LM-head partitions |
| Communication storage | Two receive buffers in both arms |
| Correctness guard | Local-producer readiness enabled in both arms |
| Reference | FIFO runtime and FIFO queue policy |
| Candidate | `dynamic_state`, identity control `zero_split`, zero borrowed blocks |

The initial short prompt was `What is 2+2?`, which becomes 36 tokens after
chat formatting and produced seven graph passes. Its first three generated
IDs were `[151667, 198, 32313]`, the beginning of a thinking response. Token
agreement does not prove the model completed the arithmetic answer correctly.

## 2 Run the CPU checks

These commands were rerun locally when packaging the code and passed. They
require Python 3 and a C++17 compiler, but no GPU or Torch import for the
isolated configuration checks.

```bash
# From the repository root on your Mac or a suitable Linux host.
python3 tests/check_queue_policy.py
python3 tests/check_dispatch_order.py
python3 tests/check_fixed_head_partitions.py
python3 tests/check_local_reduce_ready.py
python3 tests/check_runtime_alternatives.py
```

They check ready selection and bitmap logic, ordering/ownership constraints,
compile flags, cache compatibility, fixed head partitions, readiness defaults
and simulated dynamic-role protocol behavior. They do not prove GPU memory
visibility or complete-model correctness. Original historical tests are also
preserved with the earlier local source; the root tests match the root API.

## 3 Run reference and candidate separately

The following adapted helper requires the activated environment and four
allocated GPUs. It builds new compiled libraries and refuses to reuse an
existing output directory. This helper has received local Bash syntax
validation, but has not been GPU-rerun during publication.

```bash
# Terminal 2 — compute node, from repository root.
bash team24/scripts/run-confirmed-fifo.sh reference "$PSCRATCH/team24-mpk/new-reference"
bash team24/scripts/run-confirmed-fifo.sh candidate "$PSCRATCH/team24-mpk/new-candidate"
```

These two calls are a smoke comparison, not a confirmation experiment.
The historical confirmation used twelve fresh process groups in the order
reference/candidate, candidate/reference, repeated three times. Each process
had ten warmups and thirty measured invocations. Two initial sanity processes
and earlier screening data were excluded from the six confirmation pairs.

For an exact record of that procedure, read
[`run-confirmation.sh`](../experiments/zero-split-confirmation-20261123/run-confirmation.sh).
It contains old absolute paths and reused libraries. A fresh reproduction must
rebuild libraries for its own source and configuration rather than assuming
those paths exist. Keep every valid run, including slow ones; do not select
the most favorable few timings after seeing the results.

## 4 What the latency number means

For one invocation, take the maximum CUDA-event duration across its four
ranks. Summarize each process using the median of its thirty measured
invocations. Compare reference and candidate process medians in matched
pairs. The six process pairs are the units for uncertainty.

This is a fixed prefill/decode invocation, not one layer, loading time,
compilation time or a standard decode-only time-per-output-token metric.
Four ranks are not four independent experiments. Repeated calls inside one
process are not independent fresh process pairs.

The saved median-of-process-medians result is **156.333 ms versus 153.814 ms**.
The median reduction is `(reference - candidate) / reference`, or **1.61%**.
The mean paired benefit is **2.162 ms**, with a descriptive 95% t interval
**[0.840, 3.484] ms** over six pairs. The ratio is about **1.0164 times**.

The following CPU-only command recomputes those statistics from the bundled
six paired process medians. It does not revalidate the missing raw GPU data.

```bash
# Repository root — uses only bundled summary JSON and Python standard library.
python3 - <<'PY'
import json, math, statistics as st
from pathlib import Path
p = Path('team24/experiments/zero-split-confirmation-20261123/holdout-summary.json')
pairs = json.loads(p.read_text())['fresh_pairs']
assert len(pairs) == 6
reference = st.median(row['reference'] for row in pairs)
candidate = st.median(row['candidate'] for row in pairs)
benefits = [row['reference'] - row['candidate'] for row in pairs]
mean = st.mean(benefits)
half = 2.570581835636305 * st.stdev(benefits) / math.sqrt(6)
print('Reference / candidate medians ms:', reference, candidate)
print('Median latency reduction percent:', 100 * (reference - candidate) / reference)
print('Mean paired benefit ms:', mean)
print('Descriptive 95 percent paired interval ms:', mean-half, mean+half)
PY
```

The mechanism remains unisolated. Both arms preserve the graph and FIFO
worker assignment; no block changes roles in the winning configuration.
The result is workload-specific and does not meet the later stricter standard
of two positive twelve-pair confirmations. See [the findings](../FINDINGS.md).

## 5 Numerical correctness

The first pilots checked three output tokens. Later checks also examined
event counters, graph passes, partial argmax values, final reductions and
selected active-row logits, RMSNorm, attention-reduction and MLP values.
The six-pair confirmation recorded 2,328 passing rank-trial numerical records.

The important discovered bug was a reduction that had peer contributions
but no guarantee that its own GPU's producer had completed. We added a local
producer-event check before the remote wait and enabled that guard for both
candidate and matched FIFO. A separate worker re-entry cursor bug was also
fixed. Exactly-once task execution was not enough to prove correct input data.

The archived numerical checker is
[`evidence/analyze-correctness.py`](../experiments/zero-split-confirmation-20261123/evidence/analyze-correctness.py).
It requires the full original run layout: per-rank trial JSON, compiled task
graphs/metadata and BF16/raw tensor snapshots. Those tensors are not bundled
in Git. The summary is available, but a Git checkout alone cannot rerun the
complete numerical comparison. Agreement with the tested FIFO reference is
also not an independent full-model reference proof.

## 6 Collect assigned SM-profiler traces separately

The assigned tool is the unchanged `leepoly/sm-profiler`. MPK hooks record
worker phases and active scheduler warps. One thread records a worker block;
one thread records each scheduler warp. MPK's older built-in recorder is a
separate source and must not be mislabeled as the assigned tool.

The exact early build/integration procedure is
[`run-assigned.sh`](../experiments/assigned-sm-study/run-assigned.sh).
The later confirmed script has separate `profile-reference` and
`profile-candidate` invocations after bare timing. Their essential controls are:

```bash
# Terminal 2 — separate instrumented build, not a bare timing run.
export ASSIGNED="$PSCRATCH/team24-mpk/sm-profiler"
export TEAM24_ASSIGNED_SM_PROFILER=1
export TEAM24_SM_SCHEDULER_ONLY=0
export NVCC_PREPEND_FLAGS="-DTEAM24_ASSIGNED_SM_PROFILER -I$ASSIGNED/cuda"
```

Pass `--assigned-sm-profiler --assigned-save-all-trials --trace-name ...`
to the model invocation, retaining that arm's exact workload/resource settings
and using a new output/compiled directory. Do not additionally enable the
older `--profiling` recorder. The bare helper disables profiler flags, so
setting the variables above and then calling that helper will not collect
the desired trace. Use the original separate profile invocation as the
template. Full traces can be large and require capacity/overflow checks.

The adapter exports rank-specific CSV/native JSON and a Perfetto-compatible
JSON view. Perfetto displays those recorded ranges; it is not an independent
collector. Nsight is a different measurement source again.

## 7 Read the timeline and calculate bounds

Read time left to right. Each worker row is one thread block, not a GPU.
Green means inside the task timer, yellow dependency polling, orange the
following block barrier, and other colors queue/load, signaling and other
recorded work as labeled. Early historical charts merged poll and barrier.
The scheduler panel records active scheduler warps and their event work/waits.

If task durations are `d_i` and there are `P` workers, the work-sharing bound
is `sum(d_i) / P`. Subtract it from the recorded actor span to get the broad
gap. Then account for the dependency chain: tasks along that chain cannot
overlap. A stronger fixed-duration bound is
`max(sum(d_i) / P, critical-path duration)`.

We reconstructed task IDs using frozen compiler queues and verified counts,
types, graph passes and worker ownership. Task IDs were not directly emitted
for every range by the assigned library. Some analyses additionally include
FIFO queue edges; these bound a fixed assignment/order, not unlimited free
rescheduling. Profiled durations can change with instrumentation/contention,
so a bound is not a guaranteed speedup for the bare run.

Worker-time phase sums divided by worker count are accounting categories.
They do not form a causal scheduler-overhead breakdown. Concurrent waits
cannot be added as serial savings. Nested scheduler preparation must not be
double-counted with its containing event-processing interval. Local guard
timers can also be nested. GPU clocks are not aligned across devices.

### Why workers wait

A consumer needs a producer's output. The producer may be queued, computing,
or communicating. A reduction may need both local and peer outputs. Some
attention stages provide only eight independent tile tasks per GPU; the
other workers cannot automatically join those already running blocks.

Head-of-line blocking is the narrower case in which a blocked task prevents
usable later work in the same queue from running. It is not the name for all
dependency waiting. Ready-first added checking and selection costs in our
prototypes; some necessary waiting moved into the new selection timer rather
than disappearing. Those policies were slower in the reported pilots.

### Limits of readiness inference

The end of a producer signaling timer records signal issue. It is not a
proven latest time at which a consumer can see the update. Older inferred
ready-to-start intervals cannot be treated as exact detection latency or
guaranteed recoverable time. The final report narrows earlier poster claims
on this point. It also distinguishes small candidate queue delays from
dependency chains and communication progress.

## 8 Which analysis script goes with which data

| Script | Required data and scope |
| --- | --- |
| [first-run/analyze_mpk.py](../experiments/first-run/analyze_mpk.py) | Original built-in-recorder CSV; `--workers 96`. Not an assigned CSV reader. |
| [assigned-sm-study/analyze.py](../experiments/assigned-sm-study/analyze.py) | Early assigned CSV, baseline/profiled JSON, 96 workers/48 scheduler warps. Reads files beside the script. |
| [multigpu/summarize-multigpu.py](../experiments/multigpu-20261108/summarize-multigpu.py) | Original short/long per-rank trial/trace layout; rank-local accounting. |
| [confirmation/evidence/summarize-latency.py](../experiments/zero-split-confirmation-20261123/evidence/summarize-latency.py) | Full run directory; per-case `case-config.json`, `output.json`, four rank trial files. Writes latency summary. |
| [confirmation/analyze-holdout.py](../experiments/zero-split-confirmation-20261123/analyze-holdout.py) | Latency summary with the exact twelve process names/order and selection metadata. Writes six-pair statistics. |
| [confirmation/check-profile-ownership.py](../experiments/zero-split-confirmation-20261123/check-profile-ownership.py) | Full profiled traces and reconstructed task maps. Checks ownership. |
| [confirmation/evidence/analyze-wait-causes.py](../experiments/zero-split-confirmation-20261123/evidence/analyze-wait-causes.py) | Original full trace/graph layout. Historical interpretation requires the readiness caveat above. |

Many original scripts assume a particular run directory, graph schema or
worker count. Read their input handling and adjacent report before using one
on another study. Running every analysis script against an arbitrary CSV is
not a valid reproduction.

## 9 Nsight and CSV inspection

Nsight Systems was first used to inspect CUDA launches, kernel overlap,
CUDA API calls and aggregate kernel durations. The native file is `.nsys-rep`;
SQLite and CSV exports make values queryable. These historical commands are
from [`run-study-reproduce.sh`](../experiments/repeat-study/run-study-reproduce.sh):

```bash
# Historical Nsight statistics commands — require the original capture.
nsys stats --report cuda_gpu_kern_sum --format csv repeated-nsight.nsys-rep
nsys stats --report cuda_gpu_trace --format csv repeated-nsight.sqlite
nsys stats --report cuda_api_sum --format csv repeated-nsight.sqlite
```

| File kind | How to recognize it |
| --- | --- |
| Nsight kernel summary | Aggregate kernel names, counts and durations; no per-task readiness history. |
| Assigned SM-profiler CSV | Actor, SM ID, block/group IDs, event number/name, start/end and duration fields. |
| Older built-in CSV | Task type, block/group IDs and `begin_ts`, `end_ts`, `duration_ns` fields. |
| `rankN.trials.json` | Per-rank CUDA-event timing, measured/warmup flag and output/diagnostic records. |

A worker kernel can include computation and waiting. Nsight's whole-kernel
duration alone cannot identify individual in-kernel scheduler delays. Do not
sum a worker kernel and a concurrent scheduler kernel to obtain invocation
latency. For exact phase values, use the assigned CSV with its source/schema;
for model performance, use matched uninstrumented invocation timing.

## 10 Where the full data lives

The historical confirmation run is
`/pscratch/sd/r/rb895/team24-mpk/runs/zero-split-confirmation-20261123-28`.
It contains per-case rank trial files, compiled graphs/libraries, snapshots,
raw assigned traces, commands and validation outputs. This path was recovered
from saved records; its present scratch retention/access was not rechecked
during documentation work. Copy needed artifacts while access remains.

Git contains compact summaries, scripts, patches and selected figures.
It does not contain weights, compiled libraries, every raw trace or the tensor
snapshots needed for full numerical replay. Use checksums to validate transfers.
Keep hash manifests, environment records and source identities together with
new data. The two-model/batch-size matrix is still incomplete, and the final
deferred-acquire comparison was stopped before completion.

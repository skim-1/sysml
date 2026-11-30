# Team 24 MPK project history

> Historical report through November 27 2026, published to the repository on November 30.
> The saved findings and measurements are unchanged. See [setup](SETUP_PERLMUTTER.md),
> [run and analysis instructions](RUN_AND_ANALYZE.md), and [code map](CODE_MAP.md).
> Original `outputs/<study>` references map to `team24/experiments/<study>` here.
> Original `work/mirage` references identify the earlier checkout; use the code map
> to distinguish it from the confirmed snapshot at the repository root.

[Download Word](project-history.docx) or [read PDF](project-history.pdf).


From the first Perlmutter run to the final consolidation

Arnav Kaul   Sunny Kim   Ravnoor Bedi   Aadi Singla
Advisor Byungsoo Oh   Cornell CS 5470
Research record through November 27 2026

### The result to understand first

We built and profiled a dense transformer megakernel, implemented scheduling alternatives, investigated correctness failures, and ran repeated performance comparisons. One FIFO-preserving runtime configuration showed a small supported gain. No new task-ordering policy established a reliable advantage over FIFO.

The supported result is 156.333 ms versus 153.814 ms, or 1.61% lower median invocation latency, in six fresh process pairs on one fixed four-GPU workload. The underlying cause has not been isolated. Later attempts did not establish an additional gain. The last in-flight experiment was canceled at the user’s request and is incomplete.

This document explains what we did, why we did it, what the results mean, and where the evidence lives. It is based on saved scripts, trial records, traces and source snapshots. Early interpretations are labeled when later analysis narrowed or corrected them. No new GPU experiments were launched to write this document.

### The sequence of work

| Period | What happened |
| --- | --- |
| November 4 | Perlmutter setup, first dense-model run, built-in recorder and Nsight analysis. |
| November 5 to 9 | Repeated measurements, assigned SM-profiler integration, dependency analysis, four-GPU baseline and midpoint poster. |
| November 16 to 17 | Ready-first and bitmap policies, priority ordering, lending and hierarchy prototypes; correctness investigation. |
| November 22 to 23 | Local-readiness fix, stronger numerical checks, resource confirmation, lending refinements and the small FIFO implementation gain. |
| November 24 to 25 | Controlled runtime and compiler experiments against the selected incumbent. |
| Final consolidation | Search stopped; partial last experiment preserved; findings separated from hypotheses. |

*Reading guide  Sections 1 to 3 explain the system. Sections 4 to 16 tell the experimental story. Sections 17 and 18 explain the verdict and presentation answers. The appendices contain the detailed experiment ledger, source locations and actual command records.*

## 1 What the assignment asked us to study

The project brief begins with FlashMoE, a mixture-of-experts megakernel. Its general question is whether an in-kernel scheduler consumes time and GPU resources that could have been used for useful computation. Our assigned scope is the dense-model version of this problem in Mirage Persistent Kernel, or MPK.

We therefore used Qwen3-8B, a dense language model. We did not implement an MoE expert router or compare different expert counts. In this project, different tasks are pieces of dense transformer operations, such as matrix multiplication, attention, communication, reduction and token selection.

The October 26 proposal planned baseline and instrumentation work before the November 9 midpoint session and a final poster on December 7. After inspecting MPK, our initial hypothesis was that fixed queues could delay ready producers while scheduler blocks reserved compute resources. Readiness-aware selection and better resource allocation were ideas to test, not established fixes.

### What success requires

- Record scheduler and worker timelines with the assigned SM profiler.

- Compare measured span with a work-sharing lower bound and account for dependency constraints.

- Investigate scheduler latency, dependency waiting and task skew without treating every idle interval as removable overhead.

- Implement and evaluate at least one alternative scheduling policy.

- Compare uninstrumented latency and trace behavior across the planned model and GPU configurations.

A positive speedup would be useful, but the brief does not require every alternative to win. A correctly evaluated negative result can explain a real design tradeoff. An unfinished experiment or an incorrect kernel cannot establish a performance improvement.

### What remains incomplete

The recorded experiments concentrate on one dense model, batch size one, and mostly the 115-token four-GPU workload. We also measured one GPU and a 36-token prompt. The proposed full matrix of two dense model sizes and small/large batches is not complete. A clean final patch or pull request and updated final presentation are deliverables still to prepare; this record does not claim that they are already finished.

### How this connects to the class assignments

The saved class-work notes connect Assignment 1 to NVIDIA Nsight Systems and kernel summaries. Assignment 2 concerns a host-side request scheduler in vLLM, including request admission and memory use. Our project moves the scheduling question inside the GPU: its work units are tile tasks, rather than entire language-model requests. Our invocation timing is not a standard decode-only TPOT measurement.

[Assignment 1 repository](https://github.com/jamalh110/CS5470_Assignment1)

[Assignment 2 repository](https://github.com/byungsoo-oh/CS5470_Assignment2)

## 2 The GPU roles in plain language

| Term | Meaning in this project |
| --- | --- |
| GPU | The complete accelerator. Four GPUs means four devices working on model shards. |
| SM | A streaming multiprocessor inside a GPU. It provides execution resources for resident thread blocks. |
| Thread block or CTA | A cooperating group of GPU threads. A worker block executes tasks. |
| Warp | A group of 32 GPU threads. Scheduler warps process queues and events. |
| Task or tile | A bounded piece of an operator, with input/output addresses and dependency information. |
| Worker queue | The sequence of task descriptors assigned to a worker. Baseline workers consume this sequence as FIFO. |
| Completion counter | A value updated by producers so consumers can determine whether required inputs have been produced. |

Think of a worker as one team assigned a line of jobs. The team receives a job, checks whether its materials exist, performs the job, and marks its output available. The scheduler supplies job descriptors. The analogy is only a teaching aid; a worker block actually contains many cooperating GPU threads.

![Project history figure](history-images/image1.png)

*Schematic of the runtime roles. MPK can enqueue tasks before their inputs are ready. Many internal completion events update counters without launching a new task through the scheduler.*

The original measured A100 setup used 96 worker blocks and 12 scheduler blocks. Four scheduler warps fit in each scheduler block, giving 48 logical scheduler warps. Later controlled tests generally used 100 workers and eight scheduler blocks, giving 32 scheduler warps. Do not confuse scheduler warps with scheduler blocks or worker blocks with GPUs.

## 3 What the model actually computes

A prompt is tokenized into integer IDs and converted to vectors by an embedding operation. Each transformer layer normalizes those vectors, forms query/key/value projections, applies positional information and attention, projects the attention result, and runs a dense feed-forward MLP with residual connections. After the final layer, the language-model head produces vocabulary scores and token selection chooses an output ID.

![Project history figure](history-images/image2.png)

*Simplified dense-transformer flow. This is a schematic, not a measured trace. The task graph divides these operators into many tile tasks.*

### Why there are repeated graph passes

The measured graph has capacity for eight tokens per execution chunk. The short chat-formatted prompt has 36 input tokens; the long prompt has 115. The long raw prompt is “Explain how a GPU executes tasks. ” repeated twelve times. With three requested output tokens, the captured runs contain seven and seventeen graph passes, respectively. These are graph passes, not transformer layers. A longer prompt can repeat a similar task graph more times instead of creating more independent tiles in each pass.

### What LM head means

LM stands for language model. The LM head multiplies the final hidden vectors by the vocabulary projection to produce logits. Large green bands can correspond to many LM-head matrix tiles executing together. Green identifies the compute timer; it does not identify an MoE expert or prove that every arithmetic unit is busy.

### What four GPUs do

The multi-GPU runs use tensor parallelism: the GPUs hold and compute different tensor shards for the same request. They exchange partial results using GPU-initiated NVSHMEM operations and local reductions. This is not four independent requests, and it is not a pipeline that assigns one complete layer to each GPU. All four devices can participate in the same transformer layer.

## 4 From login to the first working measurement

We set up the project in /pscratch/sd/r/rb895/team24-mpk on Perlmutter. SSH provides access to the login node. Slurm allocations provide the GPU node on which the CUDA compilation and model execution run. Model weights were cached on shared scratch storage so later runs could reuse them.

The first setup used a Python 3.11 environment, PyTorch 2.6, CUDA 12.4 and an explicitly selected GCC 13 toolchain. Later four-GPU work used CUDA 12.9, OpenMPI 5.0.7 and the NVIDIA CUDA-12 NVSHMEM 3.5.21 package because the older site NVSHMEM module did not satisfy the runtime requirement. These software eras must not be mixed casually in a scaling comparison.

### Problems fixed before the first useful trace

- An optional torch.float8_e8m0fnu dtype was absent in the installed PyTorch version; the compatibility check was guarded.

- Runtime CUDA compilation selected an unsupported host compiler; the script selected the installed GCC explicitly.

- Worker and scheduler block IDs collided in recorder storage; separate logical ranges and a consistent header fixed the collision.

- The profiling build stopped after an early graph iteration and generated no output tokens; offline profiling was made to follow the normal completion condition.

- Trace capacity was increased and CPU export was moved outside CUDA timing. Later work added stronger capacity and range checks.

### What the first successful run established

The initial prompt was “What is 2+2?”. Its chat template produced 36 input tokens. We requested only three generated tokens. The baseline and profiled run both returned IDs [151667, 198, 32313], corresponding to the beginning of the model’s thinking response. This does not establish that the model eventually answered the arithmetic question correctly.

| First successful pair | Recorded value |
| --- | --- |
| Baseline CUDA-event duration | 98.081757 ms |
| Profiled CUDA-event duration | 99.643616 ms |
| Built-in trace actor span | 99.478656 ms |
| Workers | 96 |
| Recorded compute intervals | 100,198 |

These are different measurements from one initial pair. Their difference is not a reliable estimate of general profiler overhead. The first trace used MPK’s built-in recorder, not the assignment’s separate SM-profiler library. Source evidence is in outputs/first-run.

## 5 Nsight and the assigned profiler answer different questions

We first used NVIDIA Nsight Systems to inspect CUDA kernel launches, overlap, CUDA API activity and kernel summaries. In the pinned one-GPU path, workers and schedulers ran as separate persistent kernels on different streams; the multi-GPU path used a combined persistent kernel. A .nsys-rep file is the native capture. Exported SQLite and CSV files provide reproducible values. The Stats System View and CUDA GPU Kernel Summary show kernel durations and counts, but a long worker kernel can contain both useful computation and in-kernel waiting.

The repeated November 5 study measured a 97.925 ms baseline mean and 98.020 ms Nsight mean across five invocations on the same GPU. That small descriptive difference was about 0.10%. A separate instrumented process ran on another node, so its timing could not isolate recorder overhead. A separate PyTorch path produced the same three greedy token IDs; that remained a short consistency check, not complete numerical verification.

### Why we integrated the assigned tool

The assignment explicitly names leepoly/sm-profiler. We built its CUDA demonstration for sm_80 on A100, installed its Python decoder and added calls at MPK’s worker and scheduler phases. The assigned library itself remained unchanged at commit 71fb1c1629ded75ada34422951f264aa2f3a0832. In these runs, the earlier MPK recorder was disabled so the two sources could not be confused.

The assigned profiler records actual SM IDs and full-width GPU timer values. Worker recording uses one thread per block; scheduler recording uses one thread per active scheduler warp. Separate recording storage prevents collisions. The multi-GPU exporter preserves each rank separately and maps combined-kernel scheduler IDs correctly.

### What Perfetto is

Perfetto is a viewer for decoded timeline JSON. It did not collect a separate NVIDIA measurement. We exported compatible traces from the real recorder/assigned-profiler ranges so the user could zoom into worker and scheduler activity. Nsight, the built-in recorder and the assigned SM profiler remain distinct evidence sources.

| File | What it contains |
| --- | --- |
| .nsys-rep and exported .sqlite | NVIDIA capture and queryable export. |
| assigned CSV and native JSON | Fine-grained ranges from the assigned profiler. |
| Combined Perfetto JSON | A viewing format for decoded recorded ranges. |
| rankN.trials.json | Per-rank invocation times, outputs and diagnostic records. |
| validation and hash manifests | Consistency checks, source identities and artifact provenance. |

Always check a CSV’s header and provenance. A kernel-summary CSV, a per-task range CSV and a table of invocation times are not interchangeable.

## 6 How we measured a policy fairly

The early pilots used one warmup and a small number of repeated invocations from one build. Later studies used fresh process groups, ten warmups and thirty measured invocations per process. This separates a suggestive screen from a more reliable performance comparison.

### The later comparison procedure

- Fix the model, prompt, batch, generated-token count, graph and intended resource settings.

- Compile candidate variants in isolated run directories and preserve the reference libraries.

- Screen candidates separately; do not reuse screening data to confirm the winner.

- Run the selected candidate and reference in counterbalanced fresh process pairs.

- For each invocation, take the maximum rank-local CUDA-event duration across the four ranks. Then summarize each process by its median.

- Calculate paired differences and a t interval across process pairs. Keep all valid runs, including slow ones.

- Collect separate assigned-profiler runs for diagnosis. Do not substitute their durations for bare performance.

A positive paired benefit means reference minus candidate is positive: the candidate is faster. A confidence interval crossing zero does not establish a reliable improvement under our decision rule. Hundreds of repeated invocations within a few processes are not hundreds of independent experimental replicates. Four ranks of one invocation are also not independent trials.

### What the timing includes

The reported CUDA-event measurement covers the fixed MPK prefill/decode invocation. It is not a single-layer latency, a standard decode-only TPOT, or total time to load and compile the model. Host tensor snapshots and trace serialization occur after the timed interval. GPU timestamps are not subtracted between ranks.

### What correctness checks grew to include

Token agreement was the first check. Later checks also compared event-counter totals, graph passes, partial argmax values, final reductions and selected active-row logits, RMSNorm, attention-reduction and MLP values against the tested FIFO reference. Source/graph hashes and compiled-mode metadata prevented accidentally timing an incompatible cached library. Trace replay checked task types, counts and worker ownership.

These checks are stronger than matching three output tokens, but they do not constitute an independent full-model reference proof. Different node types and software eras also require their own matched controls; we do not compare a 143 ms run on one node directly with a 154 ms run on another to claim an optimization.

## 7 Dependency waiting and the lower bound

A dependency wait means the worker has a task whose required input has not yet been observed as available. For example, a reduction needs this GPU’s partial result and the peer GPUs’ contributions. Starting it early can read stale data. The worker checks a counter or NVSHMEM signal until the requirement is met, then the block synchronizes and computation begins.

A one-to-one analogy is a team assigned to assemble a table while another team is still making its legs. The first team must wait for that output. Adding more waiting teams does not make the same indivisible leg-making job faster. A scheduling change helps only if some other safe, compatible ready job can be assigned instead.

![Project history figure](history-images/image3.png)

*Teaching example only. A takes 8 units; B and C each take 4 and require A; D takes 4 and requires both. Yellow indicates dependency waiting and green task execution.*

Total work is 20 units across four workers, so W/P is 5. But A then B or C then D form a 16-unit chain. Even an ideal scheduler cannot finish before 16 while those task durations and dependencies are fixed. The 11-unit difference from W/P is therefore not all a scheduling failure.

### How that changed our interpretation of the first traces

One historical built-in-recorder trace spanned 100.580 ms. Its compute work divided by 96 was 68.885 ms, leaving 31.695 ms. Recorded wait plus barrier accounted for 29.257 ms per worker and unclassified intervals for 2.438 ms. Those are accounting categories. The measured dependency-chain bound was 96.849 ms, leaving only 3.732 ms above that tighter bound in that execution.

Those historical numbers are from the built-in recorder and must not be relabeled as assigned-profiler results. More generally, use max(W/P, critical-path duration) as the stronger fixed-duration lower bound. Measured durations can change with contention, instrumentation or a different schedule, so this is not a promised achievable speedup.

## 8 How to read the worker timeline

![Project history figure](history-images/image4.png)

*Actual early one-GPU assigned-profiler timeline. The upper panel contains 96 worker blocks; the lower panel contains 48 scheduler warps packed into 12 blocks. In this historical capture, yellow still merges polling and the subsequent barrier.*

Read time from left to right. Each worker row is one block, not one GPU. Green is time inside a compute-task timer. Yellow means the worker is in the recorded dependency-wait/barrier interval. Gray is queue/load or waiting activity as defined by the panel; purple is signaling. The scheduler panel’s blue intervals are event processing, while gray mainly records waiting for events.

A vertical green band means many workers are computing together. It does not identify experts in an MoE layer. In this dense model, large bands can be LM-head matrix tiles. Thin events are compressed in the full-run image; the exact CSV or an interactive zoom is needed for microsecond detail.

### Why only eight workers can sometimes compute

Some captured attention stages have only eight independent tile tasks available per GPU. The remaining workers cannot all join those existing blocks. The math kernel and graph granularity determine that parallelism. Four GPUs can each have a small group of active workers; this is not eight GPUs working.

A yellow interval is not proof of bad scheduling. We must determine which input is missing, whether other compatible work was ready and available, and whether moving it would shorten the chain that controls completion. Green also does not prove full arithmetic-unit utilization.

## 9 Four GPUs and the midpoint findings

We enabled MPI model sharding and NVSHMEM communication on one NVLink node, ran a four-GPU communication smoke test, corrected unsupported small sharded GEMM tiles, and expanded recording capacity for communication tasks. The assigned profiler remained unchanged. A matching software-stack one-GPU control was used for the initial GPU-count comparison.

![Project history figure](history-images/image5.png)

*Actual initial same-stack baseline means, with five measured repeats per mode. These are resource-scaling measurements, not new scheduling-policy gains.*

| Prompt | One GPU | Four GPUs | Latency ratio |
| --- | --- | --- | --- |
| 36 formatted tokens | 98.387 ms | 60.810 ms | 1.618 times |
| 115 formatted tokens | 247.020 ms | 155.408 ms | 1.589 times |

Four GPUs reduced computation per shard but added communication and synchronization. Per GPU per graph, the recorded multi-GPU graph added 13,824 sends and 4,608 local reductions. One GPU has none of these tasks, so a percentage increase from zero would be undefined.

Recorded send plus reduction task time averaged 9.770 ms per worker for the short prompt and 24.988 ms for the long prompt in that study. These overlapping task sums are not serial wall-time penalties. Reduction work is already included in the compute category. Send timers include put/quiet/signaling code, and reduction timers include quiet plus arithmetic; neither is pure wire time.

The November 9 poster presented the problem, methods, preliminary measurements and remaining plan. We revised it into the requested three-column academic format, then expanded explanations and later simplified dense prose. The poster and study guide were communication artifacts; their older statements must be read with the corrections below, rather than treated as the final research verdict.

## 10 What the early gap analysis could and could not prove

We added a marker between thread zero’s dependency-counter poll and the existing block barrier. This separated two activities that the first wait timer combined. We repeated short and long prompts and reconstructed tasks from the compiler’s fixed queue policy, including rotating graph-start assignments.

The assigned profiler emits event ranges and types, not the exact semantic task IDs we wanted for every analysis. Our scripts replay the frozen queue arrangement and validate counts, types, graph passes and worker ownership. This is a checked reconstruction for the measured policies, not a universal task-ID decoder for arbitrary MPK scheduling.

### Head blocking is narrower than dependency waiting

Dependency waiting means the current task needs an unfinished or not-yet-observed input. Head-of-line blocking adds another condition: a later task in that same queue could run, but the blocked head prevents it. Ready work on another worker is a different ownership problem. The first one-GPU analysis did not justify assuming that every waiting worker had a ready tail task to execute.

Four-GPU traces produced candidate head-blocking patterns and producer/consumer timing examples. We investigated them to distinguish queued work, privately prefetched descriptors, active producer computation and communication. Safe stealing would need ownership transfers and block-wide execution, not simply a call to GEMM from the polling thread. No cross-worker stealer was implemented or benchmarked.

### A correction to the earlier readiness interpretation

Some early reports bracketed readiness using the end of a producer’s signaling interval. Later source and instruction review established that this endpoint records signal issue, not a proven upper bound on when another observer can see the counter update. Those intervals must not be called exact detection latency, exact queue dwell or guaranteed recoverable time.

For the same reason, an early 5.765 ms ready/blocked coexistence statistic is not a speedup bound. It was elapsed wall time rather than summed worker time, and it overlapped the same run’s chain-bound gap. It cannot be added to or subtracted from that gap to predict a scheduling win. The final interpretation is deliberately narrower than the historical poster wording.

### Task skew

We also checked whether a few unusually late tiles caused the visible gate. One selected group of eight attention tiles had durations of about 85.216 to 88.288 microseconds and finishes within 0.480 microseconds. That particular group had no large finish outlier. It does not prove that skew is absent everywhere. Completion spread depends on both task start times and task durations.

## 11 Ready first and readiness bitmap experiments

The initial policy kept a bounded buffer of task descriptors for each worker. It checked candidate dependencies, cached ready bits and chose a ready task instead of blindly waiting on an unready head. A producer-priority variant also preferred tasks with larger local downstream importance. The original selected-task dependency acquire remained before computation.

| One GPU short-prompt pilot | Mean latency | Change |
| --- | --- | --- |
| FIFO | 98.334 ms | Reference |
| Ready-first and cached bitmap | 115.348 ms | 17.30% longer |
| Also producer priority | 116.180 ms | 18.15% longer |

These pilots used one warmup and five measured invocations per policy on one GPU. All generated token checks passed. They were not the later stronger tensor-level validation or independent multi-process confirmation. Extending the unchanged combined policy to the 115-token prompt still produced a regression: 246.523 ms for FIFO versus 288.992 ms, or 17.23% longer.

### Why a smaller polling category was misleading

The new policy waited for readiness inside its selection timer. Much waiting therefore moved out of the original dependency-poll category. It also scanned candidates, loaded priorities, selected a slot, performed backoff and synchronized the block. The sum of selection and polling grew. A smaller old poll timer did not mean the model became faster, and the entire new selection timer was not pure avoidable scanning cost.

### The stronger producer-published bitmap

We next implemented a separate bit for each event and graph pass. The last local producer published that bit. Workers used it for local candidate eligibility, while keeping the acquire check for data visibility and the existing NVSHMEM path for remote dependencies. Pass-specific storage prevented stale ready bits from being reused across iterations.

The four-GPU pilot was 201.977 ms versus 158.849 ms for its FIFO pilot, or 27.15% longer. The baseline itself included a slow first measured trial, so that pilot percentage is not a general effect estimate. The recorded result rejects this prototype as an improvement on the tested setup; it does not reject every bitmap design.

The baseline MPK path checks the dependency of its current FIFO task. It is not an expensive global ready-list scanner. Our prototype added selection machinery to an already simple path. These are implemented alternatives for the assignment, but they did not provide the hoped-for speedup.

## 12 Priority ordering and the compiler search

We then tried to move priority computation out of the worker loop. A static critical-path policy calculated weighted remaining dependency-chain lengths and projected a dependency-valid order onto each worker’s original task set. A control used the same lookup table while retaining FIFO order.

| Static-priority comparison | Mean invocation |
| --- | --- |
| Original FIFO | 154.699 ms |
| Identity dispatch table | 155.312 ms |
| Static critical-path priority | 218.411 ms |

The priority policy was 41.18% slower in the reported pilot. It preserved the declared task dependencies and passed its recorded output-token and trace replay checks, but those early token checks are weaker than later tensor comparisons. An acyclic graph also does not prove that a schedule is efficient.

### The concrete ordering problem

On one verified worker, FIFO executed an outgoing send before waiting for an incoming reduction. The priority queue reversed those tasks. The reduction needed remote sends, while the delayed outgoing send supplied a peer reduction. The new ordering could therefore serialize communication progress. The priority score modeled data dependencies but missed additional order imposed by fixed worker queues.

Using identical training durations, the one-pass modeled chain grew from 8.033 ms under FIFO queue constraints to 10.029 ms under the new priority queue constraints. That fixed-duration model is not a prediction of the measured slowdown, but it demonstrates why a dependency-only priority score was insufficient. Repairs that restored the favorable order reproduced the original FIFO queues rather than creating a new winning schedule.

### Searching the compiler arrangement

A later search evaluated 6,401 arrangements of independent math, communication and reduction tiles. It modeled data and FIFO edges across seventeen passes. Attention descriptors and stage boundaries remained fixed. Selected plans permuted task descriptors while reusing byte-identical GPU libraries, so no runtime readiness scan was added.

The largest training-model reduction was only about 0.078 ms. On the GPU, the selected communication family produced a mean paired benefit of 0.121 ms with 95% interval [−0.775,+1.016] ms across six fresh pairs. No reliable improvement was established. A better score in a fixed-duration model did not establish a faster real execution or global FIFO optimality.

## 13 Dynamic roles and the correctness investigation

Dynamic reassignment was an actual implementation, not merely a smaller scheduler launch parameter. A scheduler block could publish a finite portion of work, save scheduler state, act as a worker, then resume scheduling. A coarse hierarchy prototype also used GPU 0 to coordinate graph-pass admission above local FIFO schedulers. It was not a complete global ready-task scheduler.

### The first re-entry bug

A borrowed worker retained its next read position but reset its cached queue tail to zero on re-entry. Empty-queue detection relied on equality. A nonzero read position paired with a zero cached tail could bypass reload and reuse stale descriptors. Restoring the cached tail consistently with the read cursor removed the observed stall. CPU protocol checks were added.

### The remaining wrong-output problem

Correcting that bug did not remove all output inconsistency. We investigated initialization ordering, shared worker state, communication storage and task ownership. Per-task ledgers checked task counts, assigned workers and descriptor guards. Those checks passed in cases whose output was still wrong, so “every task ran” was not sufficient evidence of correct data visibility.

Adding a second communication buffer was investigated, but it did not by itself explain or fix the observed failure. A larger buffer is not automatically slower, and its presence is not a correctness proof. We retained matched buffer settings when comparing later policies.

### The first differing reduction

Stage captures located a concrete missing dependency: a reduction had the peer GPUs’ contributions but lacked a guarantee that its own GPU’s producer had finished. The diagnostic example involved local producer 98 and reduction 354. Remote completion was not evidence that the local input was ready.

We built a map from each affected reduction to its local producer event and waited on that counter for the task’s graph iteration before the remote wait and reduction. The same guard was enabled for matched FIFO controls. Diagnostic captures and subsequent normal runs passed the recorded comparisons. This fixes the reproduced workload failure; it does not prove race freedom for every model or serving mode.

A separate LM-head tail issue was also identified in worker-dependent partitioning. Later comparisons used 100 aligned head partitions and decoupled that count from the worker pool. This prevented a worker-count experiment from silently changing the head task graph. These correctness/compatibility changes must not be misreported as a new scheduling-policy speedup.

## 14 Corrected lending and resource allocation results

With the local-readiness guard enabled on both sides, normal-execution comparisons gave about 155.792 ms for FIFO and 166.081 to 166.471 ms for the corrected dynamic path. That restored correctness on the measured cases but did not improve performance. Two receive buffers remained a controlled setting in later studies; the local readiness guard, not a mandatory second tensor buffer, addressed the reproduced missing-local-input failure.

### Unified worker entry and bounded handoff

The lending kernel originally contained two inlined worker paths and scheduler state that survived computation. A unified-entry experiment reduced static code duplication and changed state storage. Corrected fresh-process comparisons still gave 155.246 ms for FIFO versus 172.291 ms for the selected lending variant, or 10.98% longer.

Source inspection showed that whole-pass lending could postpone a borrowed worker’s first task until it had published a large amount of work. We therefore implemented chunked handoff: publish a bounded prefix, execute its borrowed portion, then resume publication. The selected 64-row variant measured 171.946 ms against 155.832 ms FIFO, or 10.34% longer. It improved on a lending comparator in that experiment but still did not beat FIFO. Earlier ready-time intervals are not exact visibility measurements.

### Static allocation with unchanged task tiling

We separately compared 100 workers/eight scheduler blocks with 106 workers/two scheduler blocks. Both use 108 physical blocks. A new fixed LM-head partition parameter kept the head graph unchanged, isolating the resource-count comparison more carefully than the early 96-to-100-worker pilot.

| Eight-pair confirmation | Recorded result |
| --- | --- |
| Reference mean of process medians | 156.305 ms |
| 106-worker candidate mean | 155.520 ms |
| Mean paired benefit | +0.785 ms |
| 95% paired interval | −0.283 to +1.853 ms |
| Outcome | No reliable gain established |

The early hierarchy prototype compiled and completed initial smoke repetitions, but its evaluation was interrupted during the correctness investigation. We do not claim a validated hierarchical speedup. Work stealing was analyzed but not implemented or benchmarked. These distinctions matter when mapping our work to the assignment’s example alternatives.

## 15 The small improvement we can support

The positive result emerged from an identity control, not a new task-ordering policy. While separating the costs of dynamic lending, we tested a zero-lending split runtime. It retained the alternative worker-entry implementation, explicit worker state, preparation synchronization and runtime bookkeeping, but borrowed zero blocks and restored original FIFO control-event routing.

![Project history figure](history-images/image6.png)

*Saved six fresh process pairs from the dedicated confirmation. Each point comes from thirty measured invocations after ten warmups. Lines pair runs collected in the same experiment; lower latency is better.*

| Configuration | Median of process medians |
| --- | --- |
| Original FIFO 100 workers and 8 schedulers | 156.333 ms |
| Zero-lending FIFO-preserving runtime | 153.814 ms |

The median reduction is 1.61%, calculated as (156.333 − 153.814) / 156.333. The mean paired benefit is 2.162 ms, with descriptive 95% t interval [0.840,3.484] ms. All six fresh pairs favor the candidate. All 2,328 saved rank-trial numerical records pass, and full traces preserve the same task graph and worker assignment over seventeen passes.

The candidate was fixed using an earlier three-pair lead; those screening values were excluded. The effect direction appeared in two allocations, with one positive six-pair confirmation. This is supported evidence on the fixed workload. It does not meet the later stricter standard of two positive twelve-pair confirmations, and it has not been established across other models or batches.

We know which configuration was faster. We have not isolated which internal change caused the benefit. Code generation, memory placement and execution timing are hypotheses. “Split” describes the worker-entry implementation here, not two separately launched MoE stages. No block switched roles in the winning configuration.

## 16 Later runtime experiments and the stopped final test

After choosing the zero-lending FIFO implementation as the incumbent, we tested smaller runtime changes against it. These included descriptor prefetching, queue specialization, cooperative dispatch, ring-index arithmetic, single-producer signaling, trigger metadata, compiler function boundaries, argument storage, counter placement and counter instruction width. The detailed numeric ledger appears in Appendix A.

Some component metrics improved without lowering invocation latency. Cooperative dispatch reduced a recorded dispatch-stage measure in its diagnostic capture, for example, but its fresh end-to-end comparison remained inconclusive. Smaller static code or fewer instructions also did not imply a faster model.

![Project history figure](history-images/image7.png)

*Eight completed recent studies against the selected incumbent. Each interval uses twelve fresh process pairs within its own allocation. Positive benefit means faster. These independent experiment estimates are not pooled across nodes. The full earlier ledger is in Appendix A.*

### The last complete counter experiment

Changing local readiness operations to 32-bit instructions preserved 64-bit remote NVSHMEM counters and physical slots. Startup checks verified separate writer classes and bounded counts; all 5,208 model/configuration checks passed. Its mean paired benefit was −0.351 ms with interval [−1.655,+0.953] ms, so it did not establish a gain. Separate captures recorded shorter signaling ranges but longer polling/communication ranges; they did not isolate a hardware cause.

### The final incomplete experiment

The final prototype used relaxed checks while blocked and still required a successful acquire before computation. Source/SASS checks, 16,000 concurrent-publication rounds and 1,760 model checks through screening passed. The user stopped the search during the eighteenth fresh process. The twelve-pair comparison and final profiling are incomplete; partial timings support no completed performance conclusion. No replication was started.

## 17 What we can now claim

### Supported findings

- The assigned SM profiler was integrated and used for real worker and scheduler traces on one and four A100s.

- The tested FIFO implementation change has a small workload-specific supported gain in a separate six-pair confirmation.

- Ready-first, priority and local bitmap alternatives were implemented and measured; no tested new task-order policy established a reliable win over FIFO.

- Dynamic role switching exposed real implementation and missing-local-readiness problems. The reproduced failure was repaired and tested on the measured workload.

- A large dependency-poll category is not a clean scheduler-overhead budget. Dependencies, visibility, polling, block synchronization and instrumentation interact.

### Claims we should not make

- We solved scheduler overhead for MPK generally, or proved FIFO optimal.

- The 1.61% gain came from borrowing scheduler SMs or stealing tasks.

- Every idle worker could have helped an already running attention block.

- Signaling issue-end gives exact readiness visibility or exact detection latency.

- A fixed-duration chain residual, a sum of worker waits, or a shorter local timer predicts the bare speedup.

- The interrupted final experiment won, or all planned models and batch sizes were evaluated.

### How this fulfills the project

The instrumentation, baseline timelines, lower-bound reasoning, implemented alternatives and negative performance comparisons are substantive project outputs. The local-readiness fix and stronger validation are additional concrete engineering results. The remaining assignment work is broader fixed-configuration evaluation and a clean deliverable, not a requirement to manufacture a positive result from an unsuccessful policy.

The full two-model and batch-size matrix remains incomplete. Work stealing remains an analysis rather than an implementation; the hierarchy is a coarse admission prototype. A final report or poster should say these things plainly. No pull request is claimed as opened or merged by this document.

### The agreed next steps

Keep hill-climbing stopped. Consolidate and reproduce the existing results, preserve the validated configuration and correctness fix, clean up the opt-in experimental patches, complete the remaining assignment evaluation when authorized, and prepare the final report/poster. A final patch should be understandable without depending on this chat history.

## 18 Answers to likely presentation questions

### What is our project actually about

In-kernel scheduling overhead in MPK on a dense transformer. FlashMoE motivates the question, but our measured model is dense Qwen3-8B.

### Which parallelism do we use

Tensor parallelism across four GPUs for the same request. GPU-internal blocks execute tiles; that is a separate level of parallelism.

### Why can so many workers wait

Their next tasks may require a small group of upstream tasks. More workers cannot automatically subdivide an existing compute task.

### What is FIFO here

A worker consumes its assigned sequence in order. The compiler already supplies a graph and initial arrangement; baseline MPK can enqueue tasks before their inputs are ready.

### How is head blocking different

Dependency waiting only says the current task lacks an input. Head blocking additionally requires usable later work that the blocked queue head prevents from starting.

### Why did ready first not help

It added candidate checking and selection, and moved necessary waiting into a new timer. The tested opportunities did not outweigh that machinery in the measured runs.

### Did the new policy ever win

No new task-ordering policy established a reliable win. A FIFO-preserving worker-runtime configuration showed 1.61% lower median latency in six fresh confirmation pairs.

### Why did that configuration win

The exact cause is unisolated. Its code path, state and preparation behavior differ, while graph/order and zero lending remain fixed. Compiler/layout/timing effects are hypotheses.

### Which measurements decide performance

Uninstrumented full-invocation CUDA-event comparisons with matched controls and independent process pairs. Instrumented traces help interpretation.

### What is the most important limitation

Most later tests cover one model, one batch size, one long prompt and four A100s. The full evaluation matrix and a general causal overhead breakdown remain incomplete.

## Appendix A Completed paired experiment ledger

These are the selected candidates’ fresh paired comparisons, not screening winners presented as confirmed improvements. Benefit is reference minus candidate. An interval crossing zero is inconclusive under the comparison’s rule. Different rows use different allocations and sometimes different baselines; do not pool their absolute times.

| Experiment | Baseline | Pairs | Benefit ms | 95 percent interval ms | Finding |
| --- | --- | --- | --- | --- | --- |
| Zero-lending FIFO runtime | Original FIFO | 6 | +2.162 | [+0.840, +3.484] | Supported gain |
| Compiled queue arrangement | Original FIFO | 6 | +0.121 | [-0.775, +1.016] | Inconclusive |
| Descriptor prefetch | Selected incumbent | 6 | -0.068 | [-0.554, +0.418] | Inconclusive |
| Queue and epoch specialization | Selected incumbent | 6 | -0.658 | [-2.479, +1.164] | Inconclusive |
| Cooperative dispatch | Selected incumbent | 6 | -0.404 | [-1.198, +0.390] | Inconclusive |
| Ring-index operations | Selected incumbent | 6 | -0.129 | [-2.477, +2.219] | Inconclusive |
| Single-producer store | Selected incumbent | 12 | -4.166 | [-6.198, -2.133] | Slower |
| Trigger metadata | Selected incumbent | 12 | +0.108 | [-0.432, +0.649] | Inconclusive |
| Global counter addressing | Selected incumbent | 12 | +0.272 | [-0.166, +0.710] | Inconclusive |
| Packed trigger counts | Selected incumbent | 12 | -0.429 | [-1.535, +0.677] | Inconclusive |
| Scheduler function outlining | Selected incumbent | 12 | -1.037 | [-2.107, +0.033] | Inconclusive |
| Failed-poll backoff | Selected incumbent | 12 | -0.121 | [-0.686, +0.444] | Inconclusive |
| Stable-root assignment | Selected incumbent | 12 | +0.397 | [-0.191, +0.984] | Inconclusive |
| Scheduler argument references | Selected incumbent | 12 | -1.271 | [-1.945, -0.596] | Slower |
| Physical counter spacing | Selected incumbent | 12 | +0.303 | [-0.387, +0.993] | Inconclusive |
| 32-bit local counter operations | Selected incumbent | 12 | -0.351 | [-1.655, +0.953] | Inconclusive |

The separate fixed-graph worker-count confirmation used eight pairs and gave +0.785 ms, interval [−0.283,+1.853] ms, versus original 100-worker/eight-scheduler FIFO. It was inconclusive. Early pilots, incorrect runs, interrupted attempts, pure model searches and the canceled deferred-acquire test are not mixed into this ledger.

The old six-pair supported result is not promoted retrospectively to the later two-positive-twelve-pair standard. Only its actual experiment scope is claimed.

## Appendix B What changed in the code

The authoritative implementation for each result is its frozen executed source and source-sha256.json manifest. The current working tree can contain later edits. Later scratch snapshots are often not independent Git checkouts, so a single current Git commit is not enough to identify every historical measurement.

| File or component | Recorded work |
| --- | --- |
| persistent_kernel.cuh | Worker/scheduler instrumentation, readiness checks, policy dispatch, role transitions, local-reduction dependency map, control routing and later polling experiments. |
| runtime_header.h | Optional policy, bitmap, local-reduction and dynamic-role configuration/state fields. |
| queue_policy.h | Bounded ready selection, priority and per-pass bitmap helpers. |
| mpk_atoms.cuh | Explicit acquire/release helpers and isolated counter/polling experiments. |
| dynamic_roles.cuh and lending helpers | Finite queue endpoints, worker re-entry, role state, unified entry and chunked handoff prototypes. |
| python/mirage/mpk/persistent_kernel.py | Build flags, saved configuration metadata, cache compatibility, host initialization and diagnostic export. |
| demo/qwen3/demo.py | Model invocation options, worker/scheduler counts, independent head partitions, repeated benchmarking and output records. |
| Assigned-profiler adapter and hooks | Recording registration, decoding, rank labels, CSV/native JSON/Perfetto exports, validation and task reconstruction. |

The underlying tensor math and tile kernels were held unchanged within the later controlled comparisons. The early sharded-GEMM compatibility correction and early worker-dependent LM-head tiling changes are separate historical changes; they are not silently included in a claim of a pure scheduling-only improvement.

### Where measurements are saved

Remote root: /pscratch/sd/r/rb895/team24-mpk/runs. Local summaries, charts and compact archives: this project’s outputs directory. Inside a run, rankN.trials.json stores timing/output records; case-config.json stores settings; run.log stores the actual command/build output; compiled stores generated CUDA, metadata and shared libraries; snapshots and assigned CSV retain numerical and trace evidence.

A .npz timeline is a compact sampled view, often using 50-microsecond bins. Use the raw CSV for exact intervals. Hash manifests check source and file identities; they do not prove scheduler optimality or full-model correctness. Code-changes patches show implementation differences against the stated parent.

## Appendix C Historical commands and run records

These snippets reproduce portions of the saved historical scripts. They are records of what was executed, not a request to restart GPU experiments. Complete scripts retain the exact cached-library paths, process order, ports, flags, output locations and limits.

### Assigned profiler build and integration

```bash
make -C "$ASSIGNED/cuda" ARCH=sm_80
python -m pip install --no-deps --no-build-isolation \
  -e "$ASSIGNED/python"
export TEAM24_ASSIGNED_SM_PROFILER=1
```

Source: outputs/assigned-sm-study/run-assigned.sh. The script records the profiler commit, checks that its Git diff is empty, builds/runs its demo, and runs baseline and assigned-instrumented MPK processes.

### The later model command construction

```bash
python "$MIRAGE_HOME/demo/qwen3/demo.py" --use-mirage \
  --model Qwen/Qwen3-8B --prompt "$prompt" \
  --max-num-batched-requests 1 --max-num-pages 2 \
  --max-seq-length 118 --max-new-tokens 3 \
  --benchmark-warmup "$warm" --benchmark-repeats "$repeats" \
  --queue-policy fifo --runtime-policy "$policy" \
  --worker-blocks "$workers" --lm-head-partitions 100 \
  --scheduler-blocks "$sched" --lending-blocks "$loans" \
  --communication-buffers 2 \
  --snapshot-dir "$out/snapshots" --save-tokens "$out/output.json"
```

Source: outputs/zero-split-confirmation-20261123/run-confirmation.sh. The saved script adds --load-compiled for reused libraries or --output-dir for new builds, then launches four MPI ranks with --stdin none and no CPU binding. The winning configuration uses policy dynamic_state, identity control zero_split, workers 100, schedulers 8 and loans 0.

### Representative recorded submissions and analysis

```bash
sbatch run-on-perlmutter-shared.sh
sbatch --dependency=afterok:61425109 run-profile-comparison.sh
sbatch run-validation.sh
python3 analyze_mpk.py profile.csv --workers 96
```

The first two lines come from the initial ready-policy report; run-validation.sh is the fixed worker-count confirmation script. The final line is the original built-in-recorder analysis. Later studies used their own recorded Slurm scripts or direct salloc/srun drivers. Do not substitute one script’s methodology for another experiment.

## Appendix D Source map for the complete story

Paths below are relative to the local project outputs directory. They are the evidence entry points used to assemble this record. Reports point onward to the raw JSON/CSV, source overlays and actual scripts. Large tensor snapshots, compiled libraries and raw trace collections remain on Perlmutter when the compact local archives omit them.

| Topic | Evidence entry point |
| --- | --- |
| First setup and built-in trace | first-run/README.md |
| Nsight and repeated built-in measurements | repeat-study/README.md |
| Assigned profiler integration | assigned-sm-study/README.md |
| Separate polling and barrier follow-up | assigned-sm-followup/README.md |
| Initial four-GPU matrix | multigpu-20261108/README.md |
| Midpoint attribution | trace-attribution-20261109/README.md |
| First ready policies | scheduler-implementation-20261116/GPU-RESULTS.md |
| Long-prompt ready-policy follow-up | scheduler-long-20261116/LONG-PROMPT-RESULTS.md |
| Published bitmap and resource pilots | scheduling-alternatives-20261116/README.md |
| Static critical-path priority | static-priority-20261117/README.md |
| Priority repairs and stealing analysis | priority-repair-20261117/README.md; work-stealing-analysis-20261117/README.md |
| Early dynamic/hierarchy failures | dynamic-hierarchical-20261117/RESUME.md |
| First bad stage and local producer | dynamic-stage-capture-20261117/README.md |
| Integrated local readiness fix | local-ready-integration-20261122/README.md |
| Final worker-count confirmation | worker-capacity-validation-20261123/README.md |
| Unified and chunked lending | dynamic-unified-20261123/README.md; chunked-lending-20261123/README.md |
| Identity controls | fifo-identity-20261123/README.md |
| Dedicated small-gain confirmation | zero-split-confirmation-20261123/README.md |
| Compiler arrangement search | compiler-hillclimb-20261123/README.md |
| Later experiment index | hillclimb-summary-20261124.md; hillclimb-summary-20261125.md |
| Recent counter-width result | local-counter-width-20261125/README.md |
| Interrupted final experiment | acquire-on-ready-20261125/stopped-at-user-request.json |
| Recomputed gain and consolidation | consolidated-findings-20261126/verified-gain.json; consolidated-findings-20261126/README.md |

### Project materials

[Mirage Persistent Kernel repository](https://github.com/mirage-project/mirage)

[Assigned SM profiler repository](https://github.com/leepoly/sm-profiler)

[FlashMoE project background](https://github.com/osayamenja/FlashMoE)

The project measures MPK on a dense model. FlashMoE supplies the motivating comparison in the assignment; it is not the measured implementation in this record.

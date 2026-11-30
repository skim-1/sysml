from pathlib import Path
import json
B=[]
def add(style,text,page=False): B.append(dict(style=style,text=text,page=page))
add('title','Where does MPK spend its time?')
add('subtitle','Team 24 · Arnav Kaul, Sunny Kim, Ravnoor Bedi, Aadi Singla\nMidpoint study · November 5, 2026 · Advisor: Byungsoo Oh')
add('h1','1. Question and starting hypothesis')
add('body','Our chosen scope is MPK — scheduler overheads in a dense-model megakernel. We study Mirage Persistent Kernel (MPK) on dense transformer models. The question is simple: when workers are not computing, are they waiting for the scheduler, or for inputs that earlier tasks have not produced? Those explanations call for different fixes.')
add('h2','What a worker and scheduler do')
add('body','MPK breaks model execution into small tasks, such as a piece of a matrix multiplication. A worker block executes tasks. A scheduler warp processes completion events and arranges later work. A dependency is a rule that a task must wait for another task’s output. For example, a linear operation cannot use normalized data until normalization finishes.')
add('body','In the code revision we ran, MPK launches separate persistent worker and scheduler kernels on different CUDA streams. Both stay on the GPU while many tasks execute. Our configuration uses 96 worker blocks and 12 scheduler blocks; each scheduler block contains four active scheduler warps. This study concerns dense-model task scheduling, rather than MoE token routing.')
add('h2','Our hypothesis after reading the code')
add('body','The worker code polls for queued tasks, waits for dependency counters, executes a task, and signals its completion. The scheduler code polls event queues and processes events. Our initial hypothesis was that queue handling and scheduling could leave ready work idle, especially for small tasks. The competing explanation was that the graph exposes too little ready work: a faster scheduler cannot produce an input that has not been computed.')
add('body','We therefore instrumented these phases separately using the assigned SM profiler. Measuring the whole worker lifetime alone would hide whether it was computing, waiting for inputs, fetching work, or signaling completion.')
add('h2','What this midpoint experiment covers')
add('body','We completed one baseline case: Qwen3-8B, one request, and one A100 on Perlmutter. We collected worker and scheduler timelines, computed a work-sharing lower bound, and accounted for several worker phases. This is an initial measurement, not the full model/batch/GPU matrix or an implemented scheduler optimization.')
add('h1','2. Method: from GPU events to measurements',True)
add('h2','Use the assigned profiler')
add('body','We used leepoly/sm-profiler at commit 71fb1c1629ded75ada34422951f264aa2f3a0832 without changing its source. We first built and ran its CUDA demo for the A100 target, sm_80. We then added calls to its CUDA start/end/instant API in MPK. MPK’s older recorder was disabled for this experiment.')
add('body','One thread records each worker block’s phases. One thread in each active scheduler warp records scheduler phases. Separate buffers prevent collisions between the worker and scheduler kernel grids. The assigned profiler records the actual SM ID, block ID, warp group, event type, and full-width GPU timestamps.')
add('body','Worker phases: compute; queue wait plus descriptor loading; dependency wait plus the following block barrier; and completion signaling. Scheduler phases: queue waiting and event processing, with preparation of the next batch nested inside processing. We also record actor lifetimes and graph-start markers. These names describe the actual instrumented boundaries; dependency timing is not pure polling time.')
add('h2','Keep the workload and timing consistent')
add('body','The workload is Qwen/Qwen3-8B with batch 1, a chat-formatted 36-token prompt based on “What is 2+2?”, and three generated tokens. We use two KV-cache pages and a maximum sequence length of 39. A baseline process and an instrumented process each run one warmup and three measured invocations on the same allocated A100. Request state is reset before each invocation.')
add('body','CUDA events measure the MPK invocation. Buffer initialization happens before timing; CPU trace export happens afterward. The detailed trace is from the last measured instrumented trial. Both modes and every trial produced token IDs [151667, 198, 32313]. This checks repeatability of this short run; it does not establish full model correctness or validate a completed arithmetic answer.')
add('h2','Analyze and validate')
add('body','The assigned package exports worker and scheduler JSON files. A host-side adapter also writes a CSV and a combined Perfetto trace with a common timestamp origin. Python calculates durations from the CSV; Perfetto’s trace processor independently checks counts and sums. We reject buffer overflow and unfinished ranges, and check that worker phases do not overlap.')
add('body','The run was job 60863657 on nid001781. All 96 worker blocks and 48 scheduler warps were captured. Buffers did not overflow; all ranges closed. Perfetto imported the trace, reported no positive error/data-loss statistics in our check, and matched the CSV’s 100,198 compute events and 6,538,052,256 ns of aggregate compute.')
add('h1','3. Results: latency and worker-time accounting',True)
add('h2','What happened to end-to-end invocation latency?')
add('body','Without tracing: 97.901, 97.920, and 97.896 ms. Mean 97.906 ms; sample standard deviation 0.013 ms.\nWith the assigned profiler: 105.258, 105.158, and 105.201 ms. Mean 105.206 ms; sample standard deviation 0.050 ms.')
add('body','The instrumented mean is 7.300 ms higher, about 7.5%. These sequential same-GPU trials show that the measurement setup perturbs execution. We use the instrumented trace to describe the instrumented run; its gap is not a direct estimate of overhead in the uninstrumented run. Three trials are preliminary evidence, not a broad performance claim.')
add('image','assigned-results.png')
add('caption','Left: each dot is one measured invocation; labels show means. Right: disjoint worker phases, summed over blocks and divided by 96. This is a CSV-derived accounting chart, not a Perfetto screenshot. Scheduler time is not added to this bar because it overlaps worker time.')
add('h2','Where does the recorded time go?')
add('body','Recorded actor span: 105.169 ms. Compute work ÷ 96: 68.105 ms. Their difference: 37.064 ms.\nThat difference is accounted for as 32.515 ms dependency wait + barrier, 0.570 ms queue wait + loading, 1.355 ms completion signaling, and 2.623 ms unclassified time. Values are rounded; calculations use nanoseconds.')
add('body','The span runs from the first recorded worker/scheduler lifetime start to the final lifetime end. It excludes instructions outside those markers and is not an exact full kernel boundary measured by Nsight. The last trial’s CUDA-event invocation time was 105.201 ms; that timing has a different boundary.')
add('h1','4. What the gap means: a worker example',True)
add('h2','Why divide compute time by 96?')
add('body','Let dᵢ be a measured compute-task duration, W = Σdᵢ, and P = 96 workers. If we could spread that fixed amount of work perfectly, it would take at least W/P. In our trace, W = 6,538.052256 worker-ms, so W/P = 68.104711 ms. The observed recorded span is 105.168864 ms; the gap is 37.064153 ms.')
add('body','Adding times from simultaneous workers produces worker-time, not elapsed wall time. For example, if all 96 workers wait for 1 ms, the aggregate wait is 96 worker-ms. Dividing by 96 returns 1 ms on the same scale as the work bound. That is how we express the waiting and signaling categories on the results page.')
add('image','worker-example.png')
add('caption','Illustrative example, not measured MPK data. A takes 6 ms. B, C, and D each take 3 ms and all need A’s output. Three workers are available.')
add('body','Total compute is 6 + 3 + 3 + 3 = 15 worker-ms. Dividing by three gives a 5 ms work bound. But B, C, and D cannot start before A finishes at 6 ms. The fastest completion is therefore 9 ms. Workers 1 and 2 each wait 6 ms: 12 worker-ms of waiting ÷ 3 = 4 ms. Thus 5 ms of normalized compute + 4 ms of normalized waiting = 9 ms elapsed.')
add('h2','Waiting does not automatically mean a slow scheduler')
add('body','The 4 ms gap in this example exists even with an instant scheduler. The longest dependency chain, A followed by B, takes 9 ms. A tighter bound would be max(W/P, critical-path duration), holding measured task durations fixed. It is still a bound, not a promised speedup.')
add('body','For this assigned-profiler run, a follow-up reconstruction of the fixed worker queues gives a 97.016 ms dependency-chain bound across seven sequential iterations. That is tighter than W/P = 68.105 ms. The recorded span is 8.153 ms above the tighter bound. Part 6 explains the reconstruction and its limits: fixed measured durations do not predict a scheduler speedup.')
add('h1','5. Dependency waiting: what can we fix?',True)
add('body','A dependency wait means: “I have my task, but I cannot start because an input is not ready.” If that input truly comes from unfinished work, the task must wait.')
add('h2','A one-to-one kitchen analogy')
add('body','Station A is cooking rice. Station B already has an order to assemble a rice bowl, but it needs A’s rice. B keeps checking the “rice ready” board. Waiting for the rice is the dependency wait.')
add('body','Kitchen station → worker block.')
add('body','Order to prepare → task.')
add('body','Cooked rice → input data produced by an earlier task.')
add('body','“Rice ready” board → dependency counter checked by the worker.')
add('body','Order manager → scheduler that arranges work.')
add('h2','What is unavoidable, and what might improve?')
add('body','Unavoidable for that task: the bowl cannot be assembled before the rice exists. A faster order manager cannot remove this dependency. If every remaining order needs that rice, reassignment will not help. Shortening the wait would require speeding up the rice preparation or changing the workflow. Those changes may be difficult or outside a scheduler’s scope.')
add('body','Potentially avoidable worker idleness: if a salad order has all its ingredients ready, station B could prepare it while the rice cooks. The bowl still waits, but the station does useful work. On the GPU, a ready-first policy or work stealing might let a worker execute another compatible, ready task. This helps only if such work exists and switching does not cost more than it saves.')
add('h2','What our results do—and do not—show')
add('body','Our 32.515 ms of normalized dependency wait + barrier is a measured category, not recoverable scheduler overhead. It also includes threads meeting at a block synchronization point, like cooks checking in before proceeding. The follow-up in Part 6 finds some short intervals with ready work elsewhere, but also snapshots with no other ready task. We still need a policy experiment to measure an actual improvement.')
add('h1','6. Read the worker and scheduler timelines',True)
add('image','assigned-timeline.png')
add('caption','Measured assigned SM-profiler data, final instrumented trial. Each upper row is one worker block. Each lower row is one scheduler warp, indexed as block × 4 + warp. The horizontal axis is elapsed time from the first recorded actor start. This plot is generated from the CSV; the same intervals are available in Perfetto.')
add('body','Green means a worker is executing compute. Yellow means dependency wait plus a block barrier. Gray means queue wait/loading; purple means completion signaling. A worker row that is yellow is still alive and occupying resources while waiting for inputs. Narrow phases are easier to see after zooming in with Perfetto.')
add('body','The lower panel separates scheduler activity from scheduler lifetime. Blue means event processing; gray means polling for an event. In this trace, much of the scheduler lifetime is queue waiting. Its roughly full-run lifetime therefore cannot be treated as active scheduling cost. These intervals alone do not tell us how long a ready task waited before starting.')
add('body','The recorded SM IDs place workers on 96 distinct SMs and scheduler blocks on the other 12 in this run. Worker and scheduler kernels overlap in time. Summing their lifetimes would double-count elapsed time. Scheduler preparation is nested inside event processing and must not be added again.')
add('h2','Reading the top chart: observations and limits',True)
add('body','Read across one row to follow one worker block over time. Read down a vertical column to see what all workers are doing at the same instant. Rectangle width is duration. The row number is a worker block ID, not its SM ID.')
add('image','assigned-timeline-zoom.png')
add('caption','Zoom of the top worker panel, using the same assigned-profiler CSV. Dashed lines mark 15.0, 15.8, and 16.0 ms. The exact counts below come from timestamps, rather than estimating colors from pixels.')
add('h2','What can we actually see?')
add('body','At 15.0 ms, all 96 workers are inside compute tasks. At 15.8 ms, all 96 are in queue wait/loading. The next graph-start marker is at 15.803840 ms. By 16.0 ms, 8 workers are computing and 88 are in dependency wait + barrier. Outside this zoom, at 20.0 ms, 64 are computing and 32 are waiting at dependencies/barriers.')
add('body','In the full chart, many yellow strips line up vertically: several workers enter dependency/barrier waits together. Green beside yellow means some workers compute while others wait. The workload has seven sequential graph iterations, so recurring groups of phases are consistent with repeated execution. A recurring stripe is not, by itself, a bug.')
add('h2','Is this evidence of a problem?')
add('body','The chart alone shows workers waiting, rather than why reassignment would help. The follow-up analysis below finds no other ready, unstarted task at 16.0 ms: those 88 workers cannot be given another ready graph task at that instant. It also finds other, short intervals with ready work elsewhere. These cases need different interpretations.')
add('body','Ready work coexisting with a blocked worker is a candidate opportunity, not proof of avoidable delay. A blocked worker is already committed to its assigned task; safe switching has a cost. The analysis below separates definitely blocked intervals from ambiguous readiness/barrier timing, but does not replace a before/after scheduler experiment.')
add('body','Green means the worker is inside our compute-task timer; it does not mean every arithmetic unit is busy every cycle. The full-run view also compresses short events, so use this zoom or Perfetto for details. Our checks found no unfinished ranges or overlapping worker phases; those checks support trace consistency, not scheduler optimality.')
add('h2','Follow-up: dependencies and ready work',True)
add('body','We replayed the captured scheduler’s fixed round-robin queues. All 100,198 compute tasks across seven iterations matched worker counts, task types, graph-start workers, and dependency ordering. Identities are reconstructed from this policy, not directly logged. We used the saved trace without changing the profiler.')
add('body','We bound readiness between all producers beginning and all producers finishing their signaling phases. We compare certainly-ready, unstarted work with workers whose assigned tasks are still certainly blocked. This excludes ambiguous barrier time; it does not provide exact release timestamps.')
add('image','dependency-results.png')
add('caption','New analysis of the assigned-profiler run. Left: fixed-duration bounds versus recorded span. Right: workers waiting at two instants where the graph exposes no other ready, unstarted task.')
add('h2','What did we find?')
add('body','At 16.0 ms, 88 workers wait and 8 compute; at 20.0 ms, 32 wait and 64 compute. No other graph task is ready to start at either instant, even under optimistic bounds. The eight computing tasks at 16.0 ms are attention tiles 107–114. They finish within 0.480 microseconds of each other: this snapshot is not dominated by one unusually late tile.')
add('body','Elsewhere, guaranteed-ready work coexists with definitely-blocked workers for 5.765 ms total, across 1,535 short windows. The median continuous window is 1.888 microseconds; the longest is 17.600 microseconds. This supports investigating a policy that avoids committing workers to blocked tasks. It does not demonstrate that stealing or switching would pay for itself.')
add('h2','A tighter bound, with limits')
add('body','The longest compute dependency chains sum to 97.016 ms across the seven verified sequential executions. The tighter bound is max(68.105, 97.016) = 97.016 ms. The recorded 105.169 ms span exceeds it by 8.153 ms. This holds measured durations and the observed sequential graph structure fixed.')
add('body','These numbers are not scheduler overhead or promised savings, and must not be added together. Workers already have assigned tasks; reassignment, barriers, and instrumentation cost time. A policy still needs implementation and before/after tests.')
add('h1','7. Code changes, interpretation, and next steps',True)
add('h2','What code did we change?')
add('body','We changed MPK call sites, not the assigned profiler library or scheduling policy. In persistent_kernel.cuh, added markers surround worker queue/load (lines 1020–1090), dependency wait/barrier (1102–1141), compute (1143–1182), signaling (1184–1282), scheduler lifetime/queue/processing (1302–1565), and worker lifetime (1583–1585). Line numbers refer to the captured source snapshot.')
add('body','The new assigned_sm_hooks.cuh routes those calls to separate worker and scheduler buffers. In persistent_kernel.py, the assigned-profiler mode suppresses compilation of the old recorder. In demo.py, the new flag allocates/reset buffers before timing and exports after timing. The new assigned_sm_adapter.py uses the assigned decoder, validates buffers, and produces the CSV and combined Perfetto JSON. The patch and adapter files are in the evidence folder.')
add('h2','What do we think could help?')
add('body','The largest measured non-compute category is dependency wait plus barrier. Our next question is whether workers are being assigned blocked tasks while other ready tasks exist. A ready-first policy could postpone blocked work and allow ready work to run. Work stealing could help if ready work is unevenly distributed across worker queues. Neither policy removes a true dependency chain.')
add('body','The fixed-queue reconstruction now provides task identities and readiness bounds for this run. It identifies short candidate intervals, while ruling out another ready task at the highlighted 16.0 and 20.0 ms snapshots. A ready-first policy remains a hypothesis to implement and benchmark. Scheduler-count changes also need tests; fewer scheduler SMs could slow dispatch.')
add('h2','How this answers the project brief')
add('body','Done for one case: assigned SM-profiler integration; per-block worker and per-warp scheduler timelines; W/P lower bound and recorded-span gap; partial attribution to dependency/barrier, queue/load, signaling, and residual time; repeated invocation latency and output-repeatability checks.')
add('body','Still required for the full project: additional supported dense-model sizes, small/large batches, and 1/4-GPU runs; stronger scheduler-latency and task-skew attribution; implementation of at least one alternative scheduling policy; correctness tests, before/after timelines and latency, and a pull request. Our midpoint claim is a working measurement pipeline and initial findings. We have not completed the full assignment.')
add('h1','Appendix A. Actual allocation and profiler setup',True)
add('body','Remote run directory: /pscratch/sd/r/rb895/team24-mpk/runs/assigned-sm-20261105-01. The following commands were used in this experiment. The complete script, logs, and output checks are preserved as run-assigned.sh and session.log. Earlier-method commands are omitted.')
add('code',r'''# Mac: submit through the existing authenticated SSH connection.
ssh -S /tmp/team24-mpk-ssh -o BatchMode=yes \
  rb895@perlmutter.nersc.gov '
  d=/pscratch/sd/r/rb895/team24-mpk/runs/assigned-sm-20261105-01
  salloc -A m4999_g -N 1 -C "gpu&hbm40g" -q interactive \
    -n 1 -c 16 --gpus-per-node=1 -t 01:00:00 \
    srun --ntasks=1 --gpus-per-task=1 \
    bash "$d/run-assigned.sh" "$d" > "$d/session.log" 2>&1'

# Inside run-assigned.sh on the allocated GPU:
set -euo pipefail
set -x
source "$PSCRATCH/team24-mpk/activate.sh"
cd "$1"
ASSIGNED="$PSCRATCH/team24-mpk/sm-profiler"
git -C "$ASSIGNED" rev-parse HEAD > assigned-profiler-commit.txt
git -C "$ASSIGNED" diff --exit-code > assigned-profiler.diff
make -C "$ASSIGNED/cuda" ARCH=sm_80 > profiler-build.log 2>&1
(cd "$ASSIGNED/cuda" && ./sm_profiler_demo) > profiler-demo.log 2>&1
python -m pip install --no-deps --no-build-isolation \
  -e "$ASSIGNED/python" > profiler-install.log 2>&1
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
nvidia-smi -q > gpu-environment.txt
git -C "$MIRAGE_HOME" diff > mpk-integration.patch''')
add('h2','Where the evidence is saved')
add('body','Local folder: outputs/assigned-sm-study in the project workspace. baseline.json and profiled.json contain all trials and output token IDs. assigned.csv contains the detailed intervals; assigned.validation.json contains buffer counters and SM IDs. The profiler revision, clean diff, build/demo/install logs, GPU information, MPK patch, and new adapter files are saved alongside them.')
add('h1','Appendix B. Actual runs and analysis',True)
add('code',r'''# Same GPU: one warmup and three measured trials in each mode.
args=(--use-mirage --model Qwen/Qwen3-8B \
  --prompt 'What is 2+2?' --max-num-batched-requests 1 \
  --max-num-pages 2 --max-seq-length 39 \
  --benchmark-warmup 1 --benchmark-repeats 3)
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" \
  --save-tokens "$PWD/baseline.json" 2>&1 | tee baseline.log
export TEAM24_ASSIGNED_SM_PROFILER=1
export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DTEAM24_ASSIGNED_SM_PROFILER -I$ASSIGNED/cuda"
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" \
  --assigned-sm-profiler --trace-name "$PWD/assigned" \
  --save-tokens "$PWD/profiled.json" 2>&1 | tee profiled.log

# Mac: retrieve the actual run directory.
scp -r -o ControlPath=/tmp/team24-mpk-ssh \
  rb895@perlmutter.nersc.gov:/pscratch/sd/r/rb895/team24-mpk/runs/assigned-sm-20261105-01/. \
  outputs/assigned-sm-study/
work/plot-env/bin/python outputs/assigned-sm-study/analyze.py \
  > outputs/assigned-sm-study/analysis-console.txt
work/plot-env/bin/python outputs/assigned-sm-study/plot_explanations.py
curl -fsSL https://get.perfetto.dev/trace_processor \
  -o work/trace_processor
python3 work/trace_processor --no-agent query \
  outputs/assigned-sm-study/assigned.combined.json \
  "SELECT SUM(CASE WHEN name GLOB 'compute_*' THEN dur ELSE 0 END) AS compute_ns, SUM(CASE WHEN name GLOB 'compute_*' THEN 1 ELSE 0 END) AS compute_events, SUM(CASE WHEN dur < 0 THEN 1 ELSE 0 END) AS unclosed_ranges FROM slice; SELECT name,value FROM stats WHERE severity IN ('error','data_loss') AND value > 0;" \
  > outputs/assigned-sm-study/perfetto-validation.txt \
  2> outputs/assigned-sm-study/perfetto-validation.log''')
add('body','To inspect interactively: open ui.perfetto.dev, select Open trace file, and choose assigned.combined.json. Expand the SM/block/warp rows and zoom into an interval. Perfetto is the viewer and cross-checker; SM profiler is the collector. analysis.json contains the CSV-derived calculations; the figure scripts reproduce the charts. The toy example is explicitly illustrative.')
add('body','Sources: github.com/leepoly/sm-profiler · github.com/mirage-project/mirage (MPK revision 4d09bbadc465b50e9bc014095305c76d804da421). Perfetto command-line usage: perfetto.dev/docs/getting-started/command-line-analysis. Project requirements follow the Team 24 brief supplied with the assignment.')
text='';pos=[]
for b in B:
 pos.append([1+len(text.encode('utf-16-le'))//2,b]);text+=b['text']+'\n'
Path('outputs/mpk-concise-report.txt').write_text(text)
Path('work/assigned_report_blocks.json').write_text(json.dumps({'text':text,'positions':pos},ensure_ascii=False))
print('Words:',len(text.split()),'Blocks:',len(B))

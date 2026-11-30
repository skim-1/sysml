from pathlib import Path
import json
R=Path('outputs/assigned-sm-followup');D=json.loads((R/'summary.json').read_text())['cases'];S=D['short'];L=D['long'];snap=json.loads((R/'timeline-snapshot.json').read_text())
B=[]
def add(style,text,page=False):B.append(dict(style=style,text=text,page=page))
def mean(d,k):return d[k]['mean']
def ms(x):return f'{x:.3f}'
add('title','Where does MPK spend its time?')
add('subtitle','Team 24 · Arnav Kaul, Sunny Kim, Ravnoor Bedi, Aadi Singla\nMidpoint study · November 5, 2026 · Advisor: Byungsoo Oh')
add('h1','1. Question and starting hypothesis')
add('body','Chosen scope: MPK — scheduler overheads in a dense-model megakernel. We study Mirage Persistent Kernel (MPK) on dense transformer tasks. When workers are not computing, are they delayed by scheduling, or waiting for inputs that earlier tasks have not produced? Those explanations call for different fixes.')
add('h2','What a worker and scheduler do')
add('body','A worker block executes tasks, such as one tile of a matrix multiplication. Scheduler warps process events and put tasks in worker queues. A dependency says that one task needs another task’s output. A worker may already have its next task but still be unable to start it.')
add('body','The captured MPK implementation launches separate persistent worker and scheduler kernels on different CUDA streams. Our configuration has 96 worker blocks and 12 scheduler blocks, with four active scheduler warps in each scheduler block. Both kernels stay on the GPU while many tasks execute. This is dense-model scheduling, rather than MoE expert routing.')
add('h2','Our hypothesis after reading the code')
add('body','Workers fetch queued descriptors, poll dependency counters, synchronize their threads, execute compute, and signal completion. The scheduler assigns work to fixed per-worker queues. We initially suspected scheduling or queue ordering might leave usable capacity idle. The competing explanation was limited ready work in the dependency graph: a fast scheduler cannot supply an input that does not exist.')
add('body','We therefore used the assigned SM profiler to time these phases. We then replayed the fixed queue assignment to reconstruct task identities and checked whether ready work existed while workers were blocked. Global coexistence and a blocked head hiding ready work in the same queue are separate tests.')
add('h2','Midpoint scope')
add('body','One dense model: Qwen3-8B. One request: batch 1. One A100. Two chat-formatted prompt lengths: 36 and 115 tokens. Each case has one warmup and five measured trials per mode. A second model, larger batches, and 4-GPU evaluation remain for after the November 9 midpoint. No alternative scheduler has been implemented or benchmarked yet.')
add('h1','2. Method: collection, boundaries, and validation',True)
add('h2','Use the assigned SM profiler')
add('body','We used leepoly/sm-profiler at commit 71fb1c1629ded75ada34422951f264aa2f3a0832 without changing the library. MPK call sites use its CUDA start/end/instant API. One thread records each worker block; one thread records each active scheduler warp. Separate buffers prevent collisions between kernel grids. Events contain actual SM IDs, block/warp IDs, and full-width GPU timestamps. MPK’s old recorder is disabled.')
add('h2','Separate polling from the barrier')
add('body','The first assigned-profiler experiment combined dependency polling and a block barrier. In this follow-up, event 2 ends immediately after thread 0 finishes counter polling. Event 30 starts there and ends after the existing __syncthreads(). We did not change the scheduling policy or remove the barrier.')
add('body','The poll category includes checking a counter, loop work and sleeping, even when the first check finds the input ready. The barrier category measures thread 0’s arrival-to-return interval. Other threads may already be waiting at the barrier while thread 0 polls; that preceding block-level time is counted under polling, not counted again. Other barriers inside task execution remain inside their task timers.')
add('h2','Run and preserve every trial')
add('body','Both prompts generate three tokens. Maximum sequence lengths are 39 and 118, respectively, with two KV pages and an 8-token graph capacity. Each workload runs an uninstrumented process and an instrumented process on the same allocated GPU. Request state is reset before every invocation. The job was 60867976 on nid001112.')
add('body','CUDA events time the MPK invocation. Buffers are initialized before timing. After each measured invocation, its buffers are copied to CPU before reset; decoding/export happens after all trials. Every measured trial has CSV and validation files; the last trial of each case also has native and combined Perfetto JSON. Copies/export are outside timing, but can affect conditions between trials.')
add('h2','Validate identities and readiness bounds')
add('body','We replay the captured scheduler’s round-robin queues, including graph-start enqueues. All task counts, task types, graph-start workers, producer counts and predecessor ordering must match. Identities are reconstructed, not directly logged. A dependency is certainly released after all producers finish signaling, and cannot be released before all producers begin signaling. These bounds avoid inventing exact atomic-release timestamps.')
add('body','All ten detailed traces passed phase-overlap, buffer-capacity, range-closure and queue-replay checks. Baseline and profiled task graphs and three output IDs matched in every trial. This is short-run repeatability, not full model correctness. Perfetto independently imported both final traces and matched their compute sums, with no unfinished ranges or positive error/data-loss counters in our checks.')
add('h1','3. Results: latency and separate worker phases',True)
add('body',f'Without tracing, mean invocation latency was {ms(mean(S,"baseline_latency_ms"))} ms for the 36-token prompt and {ms(mean(L,"baseline_latency_ms"))} ms for 115 tokens. With tracing it was {ms(mean(S,"profiled_latency_ms"))} and {ms(mean(L,"profiled_latency_ms"))} ms. These are means of five measured trials per mode and prompt.')
add('image','followup-results.png')
add('caption','Left: every dot is one measured invocation. Right: mean worker-phase sums divided by 96. Scheduler time is not added because it overlaps the workers. Orange is the newly separated barrier interval; it is narrow at this scale.')
add('h2','Most of the former combined category is polling')
add('body',f'Short prompt: {ms(S["normalized_phases_ms"]["worker_dependency_poll"]["mean"])} ms polling versus {ms(S["normalized_phases_ms"]["worker_block_barrier"]["mean"])} ms barrier. Long prompt: {ms(L["normalized_phases_ms"]["worker_dependency_poll"]["mean"])} versus {ms(L["normalized_phases_ms"]["worker_block_barrier"]["mean"])} ms. These are aggregate worker-times divided by 96, not raw wall-time intervals. Polling still includes readiness checks and instrumentation; it is not all avoidable delay.')
add('h2','Where did the residual time go?')
add('body',f'For the short case, {ms(S["normalized_residual_ms"]["between_phase_markers"]["mean"])} ms lies between phase markers. About {ms(sum(x["mean"]for k,x in S["normalized_residual_ms"].items()if k!="between_phase_markers"))} ms is outside individual worker lifetimes or in startup/exit. The long case has {ms(L["normalized_residual_ms"]["between_phase_markers"]["mean"])} ms between markers. These gaps mix bookkeeping and profiler cost; locating them does not cleanly attribute or eliminate the residual.')
add('body','The added marker changes the measurement setup. The new numbers must not be pooled with the earlier combined-phase trace. All chain bounds and gaps below use instrumented task durations and are not predictions for the uninstrumented runs.')
add('h1','4. Repeatability and workload sensitivity',True)
add('image','trial-bounds.png')
add('caption','Every measured trace is shown, rather than selecting the final trial. Work gap = recorded span − work/96. Chain is the sum of per-iteration critical paths under the observed sequential graph structure. The chain is the tighter bound in every trial. Full precision is in trial-bounds.csv.')
add('body',f'Short work gap: mean {ms(mean(S,"work_gap_ms"))} ms, range {ms(S["work_gap_ms"]["min"])}–{ms(S["work_gap_ms"]["max"])}. Short chain bound: {ms(S["critical_path_bound_ms"]["min"])}–{ms(S["critical_path_bound_ms"]["max"])} ms. The span exceeds that chain bound by {ms(S["span_minus_tighter_bound_ms"]["min"])}–{ms(S["span_minus_tighter_bound_ms"]["max"])} ms. These small spreads describe five repetitions on one GPU, not variation across machines or models.')
add('h2','What changed with the longer prompt?')
add('body','Graph executions increased from 7 to 17. Attention tiles per graph stayed at 288 because graph capacity and model dimensions stayed fixed; total attention-tile executions increased from 2,016 to 4,896. A longer prompt does not automatically change tile count within one compiled graph.')
add('body',f'Mean measured attention-tile duration rose from {S["attention_mean_tile_us"]["mean"]:.1f} to {L["attention_mean_tile_us"]["mean"]:.1f} microseconds. Normalized polling per graph rose from {S["poll_ms_per_graph"]["mean"]:.2f} to {L["poll_ms_per_graph"]["mean"]:.2f} ms; polling occupied {100*S["poll_span_fraction"]["mean"]:.2f}% and {100*L["poll_span_fraction"]["mean"]:.2f}% of recorded worker capacity time. This supports workload sensitivity beyond simply repeating more graphs. It does not isolate prompt length from all input-dependent effects or prove attention alone caused the extra polling.')
add('h1','5. What the bounds mean: a worker example',True)
add('h2','Why divide work by 96?')
add('body','Let dᵢ be a measured compute-task duration, W = Σdᵢ, and P = 96 worker blocks. Even perfect sharing of that fixed work takes at least W/P. Adding simultaneous task times produces worker-time, not elapsed wall time. If 96 workers each wait 1 ms, the total is 96 worker-ms; dividing by 96 returns 1 ms on the accounting scale.')
add('image','worker-example.png')
add('caption','Illustrative example, not measured MPK data. A takes 6 ms. B, C and D each take 3 ms and need A’s output. Three workers are available.')
add('body','Total compute is 15 worker-ms, so W/P = 5 ms. Yet B, C and D cannot start until A finishes at 6 ms. They finish at 9 ms. Workers 1 and 2 each wait 6 ms: 12 worker-ms / 3 = 4 ms. Thus 5 ms of normalized compute + 4 ms of normalized waiting = 9 ms elapsed. The 4 ms gap exists even with an instant scheduler.')
add('h2','Dependencies give a tighter bound')
add('body','The longest chain A → B takes 9 ms, so max(W/P, chain) = 9 ms. For MPK, we follow the reconstructed task graph, give each task its measured compute duration, and find the longest predecessor chain. We add the paths across the verified sequential graph executions. This holds measured durations and the observed graph structure fixed.')
add('body',f'For the new short-prompt trials, the mean work bound is {ms(mean(S,"work_bound_ms"))} ms and the mean chain bound is {ms(mean(S,"critical_path_bound_ms"))} ms. The mean recorded span is {ms(mean(S,"recorded_span_ms"))} ms. The chain bound leaves {ms(mean(S,"span_minus_tighter_bound_ms"))} ms for scheduling, synchronization, instrumentation and other noncompute effects, in the instrumented run. That remainder is neither a pure scheduler tax nor a promised speedup.')
add('h1','6. Read the worker and scheduler timelines',True)
add('image','followup-timeline.png')
add('caption','New short-prompt trace, measured trial 5. Each upper row is a worker block. Each lower row is a scheduler warp. These are CSV-derived plots of assigned SM-profiler events, not screenshots. Thin horizontal white separators are plot spacing.')
add('body','Read across one row to follow a worker through time. Read down a vertical column to see all workers at the same instant. Width is duration. Worker block IDs are not SM IDs. Green means inside the compute-task timer; yellow is dependency polling; orange is the dependency-check barrier; gray is queue wait/loading; purple is signaling. A green interval does not mean every arithmetic unit is active every cycle.')
add('body','Aligned yellow strips mean many workers poll dependencies together. Green beside yellow means some workers compute while others wait. Repeated phase groups are consistent with sequential graph executions; they are not automatically scheduler bugs. Short events are compressed in this full-run view, so inspect the zoom or Perfetto for exact intervals.')
add('body','In the lower panel, blue is scheduler event processing and gray is queue waiting. Much of scheduler lifetime is polling, not active dispatch. Recorded SM IDs place workers on 96 SMs and scheduler blocks on the other 12 in these runs. Worker/scheduler lifetimes overlap and must not be added. Scheduler preparation is nested inside event processing.')
add('h2','Dependencies in plain language',True)
add('body','Imagine station A cooking rice and station B assembling a rice bowl. B already has the order but needs A’s rice. Waiting for that ingredient is a dependency wait. Kitchen station → worker block; order → task; cooked rice → input data; “rice ready” board → dependency counter; order manager → scheduler.')
add('body','The manager cannot remove the need for rice. If every remaining order needs that rice, reassignment cannot help. If a salad order has all its ingredients ready, B might prepare it while the rice cooks. The bowl still waits, but the station does useful work—if switching is safe and cheap enough.')
add('image','followup-zoom.png')
add('caption',f'New short-prompt trial 5, zoomed. At the dashed line ({snap["time_ms"]:.3f} ms), 8 workers compute attention tiles 107–114 and 88 poll dependencies. Both conservative and optimistic bounds find zero other ready, unstarted graph tasks. This is a necessary-readiness limit at that instant, not evidence that another ready task was ignored.')
add('h2','Clarify the earlier 5.765 ms and 8.153 ms')
add('body','The earlier assigned-profiler trace, before splitting the barrier, had 5.765 ms of UNION ELAPSED WALL TIME when guaranteed-ready, unstarted work coexisted with definitely-blocked workers. It is not worker-time and is not divided by 96. It covered 1,535 windows; the median continuous window was 1.888 microseconds and the maximum was 17.600 microseconds. Switching cost could consume such short opportunities; we have not measured that cost.')
add('body','In that same earlier instrumented trace, the chain bound was 97.016 ms and the recorded span was 105.169 ms, leaving 8.153 ms for scheduling, synchronization, instrumentation and other noncompute effects. The 5.765 ms overlaps the execution used for that bound gap. The two numbers cannot be added or subtracted to obtain a gain. Neither predicts the uninstrumented 97.9 ms run.')
add('body',f'The wall-time coexistence statistic is not a rigorous speedup upper bound: it excludes ambiguous readiness intervals, and changing the schedule changes future readiness and criticality. Many overlaps may be off the critical path. With the new markers, mean coexistence wall time is {S["coexistence_wall_ms"]["mean"]:.3f} ms short and {L["coexistence_wall_ms"]["mean"]:.3f} ms long; the median window is 2.880 microseconds in each new trial. These are observations, not recoverable latency.')
add('h2','Which tasks are waiting? Checks across timestamps',True)
add('body','At 16.347 ms, 8 workers compute attention. Another 64 hold output-projection tasks that need attention’s results; 8 hold normalization tasks that need the projected output; and 16 hold feed-forward matrix tasks that need the normalized output. The last 24 workers wait on later links in the same chain.')
add('body','The dependency chain is attention → output projection → normalization → feed-forward computation. Starting a later task before its input exists would read unfinished data. These counts describe workers’ current assignments, not the total number of tiles in the later stages.')
add('h2','Does this repeat elsewhere?')
add('body','We checked one timestamp during the common compute overlap of all eight attention producers, for every layer and graph iteration in all ten saved traces. All 4,320 attention-stage checkpoints showed the same 8 / 64 / 8 / 16 pattern, with no other ready, unstarted task under either readiness bound. Examples from both prompts appear below.')
add('image','../timestamp-checks/timestamp-table.png')
add('caption','A/P/N = waiting for attention/projection/normalization outputs. Layers are numbered 1–36 here; the CSV uses 0–35. Times are relative to each trial’s first recorded actor and rounded for display. These examples use measured trial 5; the complete CSV contains checks from all five trials per prompt.')
add('body','Other timestamps differ. In short trial 5: at 16.186 ms, embedding has 1 worker computing and 95 polling; at 16.407 ms, output projection has 64 computing and 32 polling; at 92.684 ms, all 96 compute matrix-multiply tasks and none poll. Attention therefore does not explain every wait. Our attention-stage checkpoints are not a random sample of all elapsed time or proof that attention dominates total latency.')
add('h2','Why the 88 workers cannot automatically join attention')
add('body','The current attention stage has eight tasks, each running on its own block of cooperating threads. Giving another worker the same task repeats work; the scheduler cannot automatically divide it. Matrix-multiply stages already expose enough tiles to use all 96 workers. Our proposal changes attention’s task division so more workers can help while preserving correct results.')
add('h1','7. Proposed experiment: finer attention tasks',True)
add('h2','What motivates the next experiment?')
add('body','At the highlighted instant, 8 attention tiles run while 88 workers poll, with no other ready task. We also found no blocked-head/ready-tail opportunity. This motivates exposing more parallel attention work, rather than expecting queue reordering alone to help.')
add('h2','Our plan and its connection to class')
add('body','We want to split the current 8 attention tasks per layer into more, smaller tasks—for example, 16 or 32 if supported—using independent head or query partitions. More workers could then share attention. Overlap is useful only where another tile is actually ready. Attention results and KV-cache updates must remain correct.')
add('body','Class inspiration: Rachee Singh’s Lecture 15, slides 13–18, shows microbatches keeping pipeline stages busy by dividing work into smaller pieces. We borrow that granularity idea. The lecture schedules training microbatches across GPUs; our proposal schedules inference attention tiles across worker blocks on one GPU. Its pipeline-bubble formula does not quantify our waits.')
add('body','Compare original tiling, finer tiling with the same FIFO policy, and finer tiling with readiness-aware dispatch. Check outputs, attention-stage time, whole-invocation latency and profiler timelines. Smaller tasks add scheduling, memory and partial-result combination costs. This is what we want to try; it is not implemented and has no measured speedup yet.')
add('h2','Code changes and remaining work')
add('body','The barrier split is in persistent_kernel.cuh, lines 1133–1136 in the captured snapshot. demo.py adds --assigned-save-all-trials and copies measured buffers after timing. assigned_sm_adapter.py uses the assigned decoder and exports every CSV; the final trial also keeps native JSON. analyze_trial.py reconstructs queues, bounds readiness, checks same-queue candidates, and accounts for phase gaps. No assigned-profiler library source or scheduling policy was changed.')
add('body','After Monday, November 9: add a second supported dense model, larger batches and 4-GPU NVLink runs; implement and test finer attention tasks and dispatch variants with output checks; compare timelines and end-to-end latency; prepare the pull request. The current evidence remains one model, batch 1, one GPU. More repetitions improve repeatability evidence, not workload coverage.')
add('body',f'Poster wording: “One dense model, batch 1, one A100; two prompt lengths; five measured traces per prompt. In the new short-prompt instrumented runs, the chain bound leaves {S["span_minus_tighter_bound_ms"]["min"]:.2f}–{S["span_minus_tighter_bound_ms"]["max"]:.2f} ms for scheduling and synchronization effects, including instrumentation and other noncompute costs. No same-queue blocked-head/ready-tail opportunity was found. Next, we want to test finer attention tasks, inspired by class microbatching.”')
add('h1','Appendix A. Actual setup and GPU runs',True)
add('body','Run directory: /pscratch/sd/r/rb895/team24-mpk/runs/assigned-sm-followup-20261105-01. The complete actual script and shell output are run-followup.sh and session.log. The same allocated GPU ran both prompt cases. These commands describe the new experiment; the earlier trace is retained only as the labeled reference discussed above.')
add('code',r'''# Mac: submit through the existing authenticated SSH connection.
ssh -S /tmp/team24-mpk-ssh -o BatchMode=yes \
  rb895@perlmutter.nersc.gov '
  d=/pscratch/sd/r/rb895/team24-mpk/runs/assigned-sm-followup-20261105-01
  salloc -A m4999_g -N 1 -C "gpu&hbm40g" -q interactive \
    -n 1 -c 16 --gpus-per-node=1 -t 01:00:00 \
    srun --ntasks=1 --gpus-per-task=1 \
    bash "$d/run-followup.sh" "$d" > "$d/session.log" 2>&1'
# Inside that script on Perlmutter:
source "$PSCRATCH/team24-mpk/activate.sh"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
ASSIGNED="$PSCRATCH/team24-mpk/sm-profiler"
BASE_NVCC_FLAGS="$NVCC_PREPEND_FLAGS"
git -C "$ASSIGNED" rev-parse HEAD > assigned-profiler-commit.txt
git -C "$ASSIGNED" diff --exit-code > assigned-profiler.diff
nvidia-smi -q > gpu-environment.txt
git -C "$MIRAGE_HOME" diff > mpk-integration.patch
# Per case: prompt/seq are read from case.json (36/39 or 115/118).
args=(--use-mirage --model Qwen/Qwen3-8B --prompt "$prompt" \
  --max-num-batched-requests 1 --max-num-pages 2 \
  --max-seq-length "$seq" --max-new-tokens 3 \
  --benchmark-warmup 1 --benchmark-repeats 5)
unset TEAM24_ASSIGNED_SM_PROFILER || true
export NVCC_PREPEND_FLAGS="$BASE_NVCC_FLAGS"
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" \
  --save-tokens "$PWD/baseline.json" 2>&1 | tee baseline.log
export TEAM24_ASSIGNED_SM_PROFILER=1
export NVCC_PREPEND_FLAGS="$BASE_NVCC_FLAGS -DTEAM24_ASSIGNED_SM_PROFILER -I$ASSIGNED/cuda"
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" \
  --assigned-sm-profiler --assigned-save-all-trials \
  --trace-name "$PWD/assigned" --save-tokens "$PWD/profiled.json" \
  2>&1 | tee profiled.log''')
add('body','The script builds both chat-formatted inputs with the cached tokenizer, sets sequence length to prompt length + 3, and asserts all trial output IDs and baseline/profiled task graphs match. All outputs were [151667, 198, 32313]; this short prefix is not a completed answer or full correctness test.')
add('h1','Appendix B. Actual analysis and evidence',True)
add('code',r'''# Mac, from the local project root: analyze every measured CSV.
python3 outputs/assigned-sm-followup/analyze_all.py
python3 outputs/assigned-sm-followup/summarize.py \
  > outputs/assigned-sm-followup/summary-console.txt
work/plot-env/bin/python outputs/assigned-sm-followup/plot_summary.py
work/plot-env/bin/python outputs/assigned-sm-followup/plot_timelines.py
# Same Perfetto query was run for short and long final traces.
python3 work/trace_processor --no-agent query \
  outputs/assigned-sm-followup/short/assigned.trial-04.combined.json \
  "SELECT COUNT(*) AS slices, SUM(CASE WHEN name GLOB 'compute_*' THEN dur ELSE 0 END) AS compute_ns, SUM(CASE WHEN dur < 0 THEN 1 ELSE 0 END) AS unclosed FROM slice; SELECT name,value FROM stats WHERE severity IN ('error','data_loss') AND value>0;" \
  > outputs/assigned-sm-followup/short/perfetto-validation.txt \
  2> outputs/assigned-sm-followup/short/perfetto-validation.log''')
add('h2','Where the numbers are saved')
add('body','Local folder: outputs/assigned-sm-followup in the project workspace. Each case has baseline.json and profiled.json with all invocation trials. assigned.trial-00.csv through -04.csv retain the measured events. Each matching -analysis folder contains dependency-analysis.json, mapped-compute-tasks.csv and task-readiness.csv. summary.json contains means, sample SDs, ranges and all values; trial-bounds.csv feeds the full trial table.')
add('body','Readiness brackets, same-queue tests, residual definitions and assumptions are documented in README.md and analyze_trial.py. Validation files record counters and SM IDs. The library commit, clean diff, GPU information, source patch, new adapter files, scripts and logs are packaged with the evidence. CPU exports are outside the GPU invocation timing.')
add('h2','Open the exact trace')
add('body','At ui.perfetto.dev, choose Open trace file and select short/assigned.trial-04.combined.json or the long equivalent. Expand the SM/block/warp rows and zoom. SM profiler collected the data; Perfetto views it and checks aggregate sums. The plots in this document are generated from the same CSVs.')
add('body','Assigned profiler: https://github.com/leepoly/sm-profiler\nMPK: https://github.com/mirage-project/mirage (base revision 4d09bbadc465b50e9bc014095305c76d804da421). Perfetto command-line documentation: https://perfetto.dev/docs/getting-started/command-line-analysis. Requirements follow the Team 24 project brief.')
add('body','Earlier assigned-profiler evidence (for the 5.765 ms / 8.153 ms reference): https://drive.google.com/file/d/1RXVjSyUD8JH1oOLA0zsqR0iSen92O5V7/view')

# Formatting revisions made after native PDF review.
for old,new in [['All ten detailed traces passed phase-overlap, buffer-capacity, range-closure and queue-replay checks. Baseline and profiled task graphs and three output IDs matched in every trial. This is short-run repeatability, not full model correctness. Perfetto independently imported both final traces and matched their compute sums, with no unfinished ranges or positive error/data-loss counters in our checks.', 'All ten traces passed overlap, capacity, range-closure and queue-replay checks. Graphs and output IDs matched in every trial. This is short-run repeatability, not full correctness. Perfetto matched compute sums for both final traces, with no unfinished ranges or positive error/data-loss counters.'], ['The wall-time coexistence statistic is not a rigorous speedup upper bound: it excludes ambiguous readiness intervals, and changing the schedule changes future readiness and criticality. Many overlaps may be off the critical path. With the new markers, mean coexistence wall time is 7.121 ms short and 17.191 ms long; the median window is 2.880 microseconds in each new trial. These are observations, not recoverable latency.', 'The wall-time statistic is not a rigorous speedup upper bound: readiness bounds exclude uncertain intervals, and rescheduling changes future readiness and criticality. Overlaps may be off the critical path. New-marker coexistence means are 7.121 ms short and 17.191 ms long; the median window is 2.880 microseconds in each trial. These are observations, not recoverable latency.'], ['We used leepoly/sm-profiler at commit 71fb1c1629ded75ada34422951f264aa2f3a0832 without changing the library. MPK call sites use its CUDA start/end/instant API. One thread records each worker block; one thread records each active scheduler warp. Separate buffers prevent collisions between kernel grids. Events contain actual SM IDs, block/warp IDs, and full-width GPU timestamps. MPK’s old recorder is disabled.', 'We used unchanged leepoly/sm-profiler, commit 71fb1c1629ded75ada34422951f264aa2f3a0832. MPK call sites record CUDA start/end/instant events for worker blocks and scheduler warps, including SM IDs and GPU timestamps. Separate buffers avoid kernel-grid collisions; MPK’s old recorder is disabled.'], ['The earlier assigned-profiler trace, before splitting the barrier, had 5.765 ms of UNION ELAPSED WALL TIME when guaranteed-ready, unstarted work coexisted with definitely-blocked workers. It is not worker-time and is not divided by 96. It covered 1,535 windows; the median continuous window was 1.888 microseconds and the maximum was 17.600 microseconds. Switching cost could consume such short opportunities; we have not measured that cost.', 'Earlier trace, before splitting the barrier: 5.765 ms of union elapsed wall time where guaranteed-ready, unstarted tasks coexisted with definitely-blocked workers. This is not worker-time or divided by 96. There were 1,535 windows: median 1.888 microseconds, maximum 17.600 microseconds. Switching cost could erase a gain; we have not measured that cost.'], ['Short work gap: mean 38.422 ms, range 38.375–38.471. Short chain bound: 97.655–97.708 ms. The span exceeds that chain bound by 9.431–9.492 ms. These small spreads describe five repetitions on one GPU, not variation across machines or models.', 'Short work gap: mean 38.422 ms, range 38.375–38.471. Short chain bound: 97.655–97.708 ms. The span exceeds that chain bound by 9.431–9.492 ms. These small spreads describe five repetitions on one GPU, not variation across machines or models. Sample SDs: work gap 0.035 ms (short) / 0.082 ms (long); chain bound 0.019 / 0.077 ms.']]:
 for b in B:
  if b["text"]==old:b["text"]=new
add("body",'New follow-up evidence: short raw traces · long raw traces · analysis and source.\nExtract both raw archives into outputs/assigned-sm-followup; extract the analysis ZIP into outputs. Each raw archive contains all five measured trials. README.md explains the calculations and boundaries.')
add("body",'Additional timestamp evidence: full 4,320-row CSV, selected examples and checking script. This analysis uses the existing traces; no new GPU execution or speedup is claimed.')
text='';positions=[]
for b in B:
 positions.append([1+len(text.encode('utf-16-le'))//2,b]);text+=b['text']+'\n'
Path('outputs/mpk-concise-report.txt').write_text(text)
Path('work/midpoint_followup_blocks.json').write_text(json.dumps({'text':text,'positions':positions},ensure_ascii=False))
print('words',len(text.split()),'blocks',len(B))

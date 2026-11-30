"""Generate a concise evidence report from completed, validated experiments."""
from pathlib import Path
import csv,json,statistics as st,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(sys.argv[1]);read=lambda f:json.loads((p/f).read_text())
s=read('holdout-summary.json');checks=read('correctness-analysis.json')['rank_trials']
assert read('runtime-config-validation.json')['all_numerical_and_config_checks_pass']
assert (p/'exit-code.txt').read_text().strip()=='0'
assert all(r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count'] for r in checks)
for r in checks:
 assert not r['attention_reduction_mismatching_elements'] and not r['mlp_reduction_mismatching_elements']
 assert all(v['mismatching_elements']==0 for v in r['same_prefix_comparison'].values())
ctx=read('execution-context.json');selected=s['selected'];ref=s['arms']['reference'];cand=s['arms']['candidate'];ci=s['descriptive_95pct_t_interval_ms']
benefit=100*(1-cand['median_process_ms']/ref['median_process_ms']);accepted=ci[0]>0
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(10,4))
for row in s['fresh_pairs']:axes[0].plot([0,1],[row['reference'],row['candidate']],color='#ccc')
for i,(key,label) in enumerate([('reference','Previous best'),('candidate',selected.replace('compile-',''))]):
 vals=s['arms'][key]['process_medians_ms'];axes[0].scatter([i]*len(vals),vals,color=['#666','#b31b1b'][i]);axes[0].plot(i,st.median(vals),'_',color='black',ms=20)
axes[0].set(xticks=[0,1],xticklabels=['Previous best',selected.replace('compile-','')],ylabel='Median maximum-rank invocation time (ms)',title='Twelve fresh process pairs')
d=[r['benefit_ms'] for r in s['fresh_pairs']]
axes[1].bar(range(1,len(d)+1),d,color=['#b31b1b' if x>0 else '#888' for x in d]);axes[1].axhline(0,color='black',lw=.8)
axes[1].set(xlabel='Process pair',ylabel='Previous best minus candidate (ms)',title=f'Mean {s["mean_paired_benefit_ms"]:.3f} ms; 95% interval\n[{ci[0]:.3f}, {ci[1]:.3f}] ms')
fig.tight_layout();fig.savefig(p/'fresh-confirmation.png',dpi=170);fig.savefig(p/'fresh-confirmation.pdf');plt.close(fig)
with (p/'fresh-pairs.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['reference','candidate','benefit_ms']);w.writeheader();w.writerows(s['fresh_pairs'])
lat=read('latency-summary.json');screen=[r for r in lat if r['case'].startswith(('compile-','mechanism-'))]
with (p/'screening-latency.csv').open('w',newline='') as f:
 fields=['case','measured_invocations','incorrect_invocations','median_max_rank_ms','min_max_rank_ms','max_max_rank_ms']
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in screen)
lines=[f'# MPK runtime hill climb: {p.name}', '',f'Allocation **{ctx["allocation"]}**, four A100s, node `{ctx["node"]}`. All {len(checks):,} rank/trial correctness records pass.', '',
 f'**{selected}**: previous-best median **{ref["median_process_ms"]:.3f} ms**, candidate **{cand["median_process_ms"]:.3f} ms** ({abs(benefit):.2f}% {"lower" if benefit>=0 else "higher"} median latency). Mean paired benefit **{s["mean_paired_benefit_ms"]:.3f} ms**, descriptive 95% t interval **[{ci[0]:.3f}, {ci[1]:.3f}] ms**.', '',
 'The candidate passes the predeclared positive-interval rule and becomes the new incumbent.' if accepted else ('The candidate is slower in this confirmation: the entire paired interval favors the incumbent. Retain the incumbent.' if ci[1]<0 else 'The candidate does not establish an improvement under the predeclared positive-interval rule. Retain the incumbent.'), '',
 '![Fresh confirmation](fresh-confirmation.png)', '',
 '## What stayed fixed', '',
 'Dense Qwen3-8B; tensor parallelism across four A100s; batch 1; 115 formatted prompt tokens; three generated tokens; 17 graph passes. Raw prompt: `"Explain how a GPU executes tasks. " * 12`. Each GPU has 100 worker blocks and eight scheduler blocks. Two alternating receive buffers, the local-reduction guard and 100 LM-head partitions remain fixed. No attention, tensor math, tiles, data graph or FIFO ordering was changed.', '',
 '## How the comparison works', '',
 'The previous best is selected using completed earlier experiments. The single candidate was declared before execution; screening timings are excluded from confirmation. Confirmation uses twelve fresh counterbalanced process pairs, ten warmups and 30 measured invocations per process. Each invocation is summarized by the maximum rank-local CUDA-event duration. Twelve process pairs are the uncertainty units. This measures the fixed prefill/decode invocation, not one transformer layer.', '',
 '| Pair | Previous best (ms) | Candidate (ms) | Benefit (ms) |','|---:|---:|---:|---:|']
for i,r in enumerate(s['fresh_pairs'],1):lines.append(f'| {i} | {r["reference"]:.3f} | {r["candidate"]:.3f} | {r["benefit_ms"]:.3f} |')
if benefit>0 and s['mean_paired_benefit_ms']<=0:
 lines += ['', 'The median is slightly lower while the mean paired benefit is negative. Both summaries retain every process: one candidate process is slower than the others. No observation was discarded. The uncertainty interval spans zero, so the small median difference is not a confirmed win.', '']
lines += ['', '## Controls and screening', '', '| Case | Screening process median (ms) |','|---|---:|']
for r in screen:lines.append(f'| {r["case"]} | {r["median_max_rank_ms"]:.3f} |')
lines += ['', 'These screen/process values are descriptive and excluded from confirmation. They do not establish an independent speedup for every control. Source and compiled-configuration witnesses distinguish the controls from accidentally reusing a cached library.', '']
if (p/'nsight-mechanism.json').exists():
 lines += ['The rebuild control retains the prior zero-lending path at cap 16. The pruning control removes the unreachable lending entry while retaining allocations, prepare synchronization and epoch publication. The prefetch controls change only the maximum number of task descriptors loaded together: 4, 8 or 20 instead of 16.', '']
 n=read('nsight-mechanism.json');groups={k:[r for r in n['processes'] if r['kind']==k] for k in ['fifo','sync','zero']}
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for i,(kind,rr) in enumerate(groups.items()):
  v=[r['mean_same_rank_persistent_ms'] for r in rr];axes[0].scatter([i]*3,v,color=['#777','#cf9b28','#b31b1b'][i]);axes[0].plot(i,st.mean(v),'_',color='black',ms=20)
  v=[r['mean_same_rank_residual_ms'] for r in rr];axes[1].scatter([i]*3,v,color=['#777','#cf9b28','#b31b1b'][i]);axes[1].plot(i,st.mean(v),'_',color='black',ms=20)
 for a in axes:a.set(xticks=[0,1,2],xticklabels=['FIFO','Sync only','Zero-lending'],ylabel='Milliseconds')
 axes[0].set_title('Actual persistent-kernel duration');axes[1].set_title('Event interval minus prepare + persistent')
 fig.suptitle('Nsight Systems: three fresh processes per arm (instrumented)');fig.tight_layout();fig.savefig(p/'nsight-mechanism.png',dpi=170);plt.close(fig)
 lines += ['## Where the earlier gain occurs', '', 'Nsight Systems captures the unchanged cached original FIFO, synchronization-only and zero-lending binaries. Three fresh processes per arm contain three captured invocations each. For additive accounting, all components of one invocation use the same rank that has the largest CUDA-event duration.', '', '| Nsight arm | Event interval | Persistent kernel | Prepare kernel | Residual |','|---|---:|---:|---:|---:|']
 for kind,rr in groups.items():
  v=[st.mean(r[k] for r in rr) for k in ['mean_event_ms','mean_same_rank_persistent_ms','mean_same_rank_prepare_ms','mean_same_rank_residual_ms']]
  lines.append('| '+kind+' | '+' | '.join(f'{x:.4f}' for x in v)+' |')
 deltas=[r['benefit_components_ms'] for r in n['comparisons'] if r['comparison']=='fifo-minus-zero']
 means={k:st.mean(r[k] for r in deltas) for k in deltas[0]}
 lines += ['',f'Across the three blocks, FIFO-minus-zero event benefit averages {means["mean_event_ms"]:.4f} ms: {means["mean_same_rank_persistent_ms"]:.4f} ms in persistent-kernel duration, {means["mean_same_rank_prepare_ms"]:.4f} ms in prepare duration and {means["mean_same_rank_residual_ms"]:.4f} ms in the residual. Positive means zero-lending was faster. These instrumented observations locate the difference but do not by themselves identify an executed instruction, spill or cache mechanism.', '',
 'The residual can include host/launch gaps and other device work. It is not a direct scheduler-overhead measurement. CPU synchronization API durations overlap GPU execution and must not be added as separate costs. Rank-local durations are compared; absolute GPU clocks are not aligned.', '', '![Nsight mechanism controls](nsight-mechanism.png)', '']
else:
 lines += ['## Single-producer completion signaling', '', 'The existing worker publishes a local task completion by atomically incrementing an event counter. The prototype replaces that operation with a release-store of the current iteration for local EMPTY events that have exactly one producer. The eligible EMPTY-event path also skips unused event-dispatch bookkeeping. Shared counters and BEGIN/END/termination controls keep their existing handling. Task ordering, task-to-worker assignments, attention/GEMM code, data graphs, buffers and allocation layout are unchanged.', '', 'A host-side graph validator checks the supported control structure, exact producer count and topological local dependencies. It also includes the existing local-reduction guard. Every eligible producer must precede the local pass-end task, so a later pass cannot overtake its completion store. Unsupported graphs are rejected before execution. The actual C++ validator proves 4,709 events on each GPU: 80,053 completion operations per GPU over 17 passes. The compiled proof tuple and cache metadata are checked in every trial.', '', 'The local counter store uses release ordering; consumers retain their original acquire checks. Remote-event updates and events with several producers keep atomics. This changes the synchronization implementation, not the mathematical computation. A positive comparison would establish the combined fast path; it would not isolate the store from the removed EMPTY-event bookkeeping. Numerical agreement and matching final counters provide separate checks; agreement with FIFO is not a general proof for arbitrary graphs.', '', 'A release-store need not have become globally visible when its timer ends. Therefore this report calls that phase **signaling issue** and deliberately omits readiness/detection-latency estimates based on signal-end timestamps. Compute-only dependency/FIFO bounds remain valid relaxations: signaling, dispatch and transport are assigned zero cost. No extra instrumentation fence is added to the candidate.', '']
if (p/'baseline-chain-signaling-audit.json').exists():
 a=read('baseline-chain-signaling-audit.json')
 lines += ['## Does this target occur on a dependency chain?', '', f'A read-only audit of the earlier baseline finds {a["chain_task_counts"]["eligible_single_producer"]:,} eligible tasks among {a["selected_compute_chain_tasks"]:,} tasks on its compute-duration longest path. They are mainly residual linear tasks. Their recorded signaling ranges total {a["recorded_signaling_ms_on_selected_chain"]["eligible_single_producer"]:.3f} ms along that selected path. This shows that the candidate touches tasks on a dependency chain; it does not establish that their signaling is delaying total execution.', '', 'The path is selected using compute durations only. Signaling ranges include profiling/bookkeeping and can overlap dependent work, so their sum is neither a recoverable saving nor a speedup bound. End-to-end fresh timing remains the decision criterion. See `baseline-chain-signaling-audit.json`.', '']
if (p/'shared-counter-runs-audit.json').exists():
 audit=read('shared-counter-runs-audit.json');rr=audit['ranks'];assert len(rr)==4
 lines += ['## Another idea ruled out before implementation', '', 'Could workers batch adjacent updates to a shared completion counter? In the earlier baseline, each rank has 194,004 local shared-counter completions over 17 passes, but every consecutive same-counter run on a FIFO worker has length one. Simple per-worker consecutive-update batching therefore eliminates zero updates in this graph. Cross-worker aggregation would require a different protocol and its own overhead; no benefit is inferred. See `shared-counter-runs-audit.json`.', '']
if (p/'profile-accounting.json').exists():
 profiles=read('profile-accounting.json');phases=['compute','communication','dependency_poll','block_barrier','queue_load','completion_signaling','other'];palette=['#159f7d','#337ebd','#e6ad00','#e87500','#a3a7ad','#8070b5','#eee']
 fig,ax=plt.subplots(figsize=(10,3.5));phase_rows=[]
 for i,name in enumerate(['profile-reference','profile-candidate']):
  rr=[r for r in profiles if r['case']==name];assert len(rr)==4
  vals=[st.mean(r['unclassified_ms_per_worker'] if k=='other' else r['phases_ms_per_worker'].get(k,0) for r in rr) for k in phases];phase_rows.append(vals);left=0
  for k,color,v in zip(phases,palette,vals):
   ax.barh(i,v,left=left,color=color,label=('signaling issue' if k=='completion_signaling' else k.replace('_',' ')) if i==0 else None);left+=v
 ax.set(yticks=[0,1],yticklabels=['Previous best',selected.replace('compile-','')],xlabel='Recorded ms per worker, mean of four ranks',title='Assigned SM profiler: separate instrumented invocations',ylim=(1.7,-.7));ax.legend(loc='upper center',bbox_to_anchor=(.5,-.25),ncol=4,frameon=False,fontsize=8);fig.subplots_adjust(left=.18,right=.99,top=.86,bottom=.33);fig.savefig(p/'worker-phase-accounting.png',dpi=170);plt.close(fig)
 lines += ['## Assigned SM profiler', '', f'One separate fully instrumented invocation per arm follows ten warmups. Profile allocation: {ctx.get("profile_allocation",ctx["allocation"])}, node {ctx.get("profile_node",ctx["node"])}. Each case uses the unchanged assigned `leepoly/sm-profiler`. Full tracing perturbs runtime; these values must not be subtracted from the bare latency.', '', '| Instrumented arm | Compute | Communication | Poll | Barrier | Queue/load | Signaling issue | Other |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for name,vals in zip(['Previous best',selected],phase_rows):lines.append('| '+name+' | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
 lines += ['', 'Values are recorded ms per worker, averaged over four ranks. Polling includes necessary producer waits as well as detection delay. Concurrent waits are not additive serial savings. Green task timing does not mean every arithmetic unit is busy.', '', '![Assigned profiler phase accounting](worker-phase-accounting.png)', '', '![Assigned-profiler worker timelines](worker-timelines.png)', '', 'Each row is one worker block. Timelines sample at 50 µs using each rank’s own first actor as its origin; GPU clocks are not cross-aligned. Short events can disappear in this view. Exact raw CSV files and tensor snapshots remain in the remote run directories identified in the provenance manifest.', '']
 if selected.startswith('compile-prefetch'):
  lines += [f'The selected prefetch control records {phase_rows[1][4]:.3f} ms per worker in queue/load versus {phase_rows[0][4]:.3f} ms for the parent. Compute records {phase_rows[1][0]:.3f} versus {phase_rows[0][0]:.3f} ms. A smaller descriptor batch can require more refills; these measurements show the resulting tradeoff rather than an automatic reduction in overhead. Queue/load includes waiting for enqueued work and is not pure bookkeeping. These concurrent worker differences are not serial wall-time savings.', '']
 lines += ['## Work-conserving lower bound and gap', '', 'For one GPU, T_work = sum of measured compute/communication task durations divided by 100 workers. This relaxes dependencies and dispatch costs. The actor-span minus T_work gap therefore contains necessary dependency stalls as well as runtime effects; it is not a pure scheduler-overhead measurement.', '', '| Instrumented arm | Mean rank actor span (ms) | Mean rank work/P (ms) | Mean rank gap (ms) |','|---|---:|---:|---:|']
 for name in ['profile-reference','profile-candidate']:
  rr=[r for r in profiles if r['case']==name]
  lines.append(f'| {name} | {st.mean(r["trace_actor_span_ms"] for r in rr):.3f} | {st.mean(r["work_bound_ms"] for r in rr):.3f} | {st.mean(r["work_bound_gap_ms"] for r in rr):.3f} |')
 lines += ['', 'Each value averages the four independently measured rank-local quantities. The critical-chain bounds below use the dependency graph across ranks and measured task durations, without aligning GPU clock origins.', '']
 rr0=[r for r in profiles if r['case']=='profile-reference'];rr1=[r for r in profiles if r['case']=='profile-candidate']
 issue=[st.mean(r['phases_ms_per_worker']['completion_signaling'] for r in rr) for rr in [rr0,rr1]]
 lines += ['## Did completion signaling become cheaper?', '', f'Recorded signaling-issue ranges average {issue[0]:.3f} ms per worker for the incumbent and {issue[1]:.3f} ms for the candidate. The phase also includes runtime bookkeeping and profiling. It covers all task completions, including those that retain atomic operations. The store timer does not bound visibility, so it is not a direct completion-detection latency measurement. Concurrent worker phase differences cannot be added as serial end-to-end savings.', '']
 fig,axes=plt.subplots(1,2,figsize=(10,3.8))
 for i,rr in enumerate([rr0,rr1]):
  for ax,key in [(axes[0],'completion_signaling'),(axes[1],'dependency_poll')]:
   vals=[r['phases_ms_per_worker'][key] for r in rr]
   ax.scatter([i]*4,vals,color=['#666','#b31b1b'][i]);ax.plot(i,st.mean(vals),'_',ms=22,color='black')
 for ax in axes:ax.set(xticks=[0,1],xticklabels=['Previous best','Single-producer stores'],ylabel='Recorded ms per worker')
 axes[0].set_title('Completion signaling issue');axes[1].set_title('Dependency polling (includes necessary waits)')
 fig.suptitle('Separate instrumented captures; points are four concurrent ranks');fig.tight_layout();fig.savefig(p/'completion-signaling.png',dpi=170);plt.close(fig)
 lines += ['![Completion issue and worker polling](completion-signaling.png)', '']
 if (p/'wait-causes-and-global-bounds.json').exists():
  bounds=read('wait-causes-and-global-bounds.json');lines += ['| Instrumented arm | Data-chain bound | Data + FIFO-chain bound | Maximum rank actor span |','|---|---:|---:|---:|']
  for r in bounds:lines.append(f'| {r["case"]} | {r["cross_gpu_dependency_chain_bound_ms"]:.3f} | {r["fixed_queue_chain_bound_ms"]:.3f} | {r["maximum_rank_actor_span_ms"]:.3f} |')
  lines += ['', 'Bounds use each capture’s own measured task durations and relax dispatch, signaling and transport costs. A lower measured-duration bound with the same graph is not a shorter dependency structure or a promised speedup.', '']
if (p/'local-handoff-intervals.json').exists():
 h=read('local-handoff-intervals.json');groups=['eligible_single_producer','other_local_dependencies'];short=['Single-producer input','Other local input']
 fig,axes=plt.subplots(1,2,figsize=(10,4));labels=['Incumbent','Single-producer stores']
 lines += ['## Observed local producer-to-consumer handoffs', '', 'We match the same task/pass consumers that were already inside their polling phase when the last required local producer entered signaling, in both captures. The interval ends when the consumer leaves polling. This uses signaling-start as a lower endpoint; it never treats a release-store timer end as a visibility guarantee. Remote-input and reduction/control cases are excluded.', '', '| Consumer input | Matched intervals | Incumbent median (us) | Candidate median (us) | Incumbent P95 (us) | Candidate P95 (us) |','|---|---:|---:|---:|---:|---:|']
 for i,(key,label) in enumerate(zip(groups,short)):
  rr=[r for r in h['ranks'] if r['group']==key and r['matched_consumer_intervals']>0]
  if not rr:continue
  values=[st.mean(r[arm+'_us_p50_p95_p99_max'][q] for r in rr) for q in [0,1] for arm in ['reference','candidate']]
  lines.append('| '+label+' | '+str(sum(r['matched_consumer_intervals'] for r in rr))+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
  for q,ax in enumerate(axes):
   for j,arm in enumerate(['reference','candidate']):ax.bar(i+(j-.5)*.32,values[q*2+j],width=.30,color=['#777','#b31b1b'][j],label=labels[j] if i==0 else None)
 for q,ax in enumerate(axes):ax.set(xticks=[0,1],xticklabels=short,ylabel='Microseconds',title=['Mean rank-local median','Mean rank-local P95'][q])
 fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,frameon=False,fontsize=9);fig.suptitle('Observed signal-start to poll-end intervals; matched local consumers');fig.tight_layout(rect=(0,.09,1,.96));fig.savefig(p/'handoff-intervals.png',dpi=170);fig.savefig(p/'handoff-intervals.pdf');plt.close(fig)
 lines += ['', 'Table percentiles average four rank-local percentiles, not one pooled percentile. The interval includes signaling issue/visibility, polling detection and timer/runtime overhead. It is not pure scheduler latency, cannot isolate the store visibility cost, and is not serial recoverable time. These are two separate instrumented captures, not extra independent timing trials.', '', '![Matched local producer-to-consumer intervals](handoff-intervals.png)', '']
 with (p/'handoff-intervals.csv').open('w',newline='') as f:
  fields=['rank','group','matched_intervals','reference_p50_us','candidate_p50_us','reference_p95_us','candidate_p95_us'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for r in h['ranks']:
   if r['matched_consumer_intervals']<=0:continue
   w.writerow(dict(rank=r['rank'],group=r['group'],matched_intervals=r['matched_consumer_intervals'],reference_p50_us=r['reference_us_p50_p95_p99_max'][0],candidate_p50_us=r['candidate_us_p50_p95_p99_max'][0],reference_p95_us=r['reference_us_p50_p95_p99_max'][1],candidate_p95_us=r['candidate_us_p50_p95_p99_max'][1]))
if (p/'compiler-resource-audit.json').exists():
 rr={r['case']:r for r in read('compiler-resource-audit.json')}
 a,b=rr['compile-control'],rr['compile-store']
 lines += ['## What the compiler inspection does and does not explain', '', f'Rank-zero bare kernels report the same 255 registers, 896-byte stack and 2,288-byte shared allocation. The persistent entry has {a["static_instruction_count"]:,} static instructions in the fresh control and {b["static_instruction_count"]:,} in the candidate. Static local-load sites change from {a["static_opcode_counts"]["LDL"]} to {b["static_opcode_counts"]["LDL"]}; call and local-store site counts remain unchanged. These are static counts, not measured executed spills or cache misses. They do not identify the cause of the regression. The candidate changes both the event predicate/control flow and the completion operation; end-to-end timing alone cannot separate those effects.', '']
if (p/'profile-ownership-validation.json').exists():
 ownership=read('profile-ownership-validation.json');assert len(ownership)==4 and all(r['graph_and_fifo_worker_assignment_identical'] for r in ownership)
 lines += ['All four assigned-profiler rank captures reconstruct the same FIFO worker assignment over all 17 passes. Reconstruction is checked against recorded task types/counts; the CPU mapping checks and numerical checks provide separate evidence.', '']
if (p/'static-sass-comparison.json').exists():
 comp=read('static-sass-comparison.json').get('rebuild_control_comparison',{})
 if comp.get('only_assert_source_line_immediates_changed'):
  lines += ['The rebuild control has the same persistent-kernel static instruction stream as the earlier zero-lending library except for assertion source-line immediates. This supports its role as a build control; it does not establish identical runtime memory placement or traffic.', '']
if (p/'fanin-analysis.json').exists():
 lines += ['## Another target checked: completion counters', '', 'A read-only diagnostic of the earlier reference trace groups signaling by event fan-in. Median recorded signaling ranges are 1.504 microseconds for single-producer events and 1.120 microseconds for events with at least 32 producers. The task mixes differ, and a signaling range includes bookkeeping and profiling. This does not prove atomic contention absent, but it does not support prioritizing a high-fan-in counter hierarchy. See `fanin-analysis.json` for all buckets and caveats.', '']
lines += ['## Most useful follow-up', '', 'Use a control with the same eligibility branch and EMPTY-event bookkeeping but retain the original atomic increment. Also test loading the immutable trigger count once and reusing it across the atomic operation. The present fast path checks that metadata before the branch, while the retained atomic body reads it after a memory-clobbering operation. These controls would separate predicate/metadata cost from changing the signaling primitive. They are proposed experiments, not an established fix or speedup. Fresh uninstrumented comparisons remain necessary.', '']
lines += ['## Validation and limits', '', f'{len(checks):,} rank/trial records pass token, counter, partial-argmax, attention/MLP reduction and selected active-row tensor agreement with the tested FIFO reference. Exact task-graph and compiled configuration checks pass. All zero-lending role counters remain zero. This is agreement with FIFO, not an independent full-model reference proof.', '', 'This candidate is tested on the zero-lending runtime path. One model, batch and prompt are tested. Each bare confirmation uses one allocation; SM captures may use a separate allocation, identified above. A positive result should be confirmed on another allocation and workload. A negative result rules out this tested implementation/configuration, not every possible scheduling design. Both the parent and these controls retain FIFO task ordering; no dynamic reassignment or work stealing is being claimed.', '',
 '## Reproduction and evidence', '', 'The per-study commands are saved in `executed-driver.sh`. Additional drivers and restarts are identified in `execution-context.json` and documented below. `run-allocation.sh` records the GPU allocation and runs the study as its main command. `case-config.json` and `run.log` in each remote case record the actual settings and output. `execution-context.json` identifies the allocation. `source-sha256.json` and `executed-source-overlay.tar.gz` identify the executed source, libraries, assigned profiler and raw traces.', '',f'Remote run directory: `/pscratch/sd/r/rb895/team24-mpk/runs/{p.name.rsplit("-",1)[0]}`. See `execution-context.json` and saved raw artifact paths for the exact run directory.', '', 'Machine-readable results: `fresh-pairs.csv`, `screening-latency.csv`, `holdout-summary.json`, `correctness-analysis.json`, `runtime-config-validation.json` and, where collected, `nsight-invocations.csv` and `profile-accounting.json`.', '']
if (p/'confirmation-restart.md').exists():
 lines += ['## Launch-script correction', '', 'The first confirmation attempt was rejected by the compiled-cache guard before the candidate kernel launched: a shell variable holding the selected prefetch cap was overwritten by the reference case. Per-case variables were made local, the interrupted pair was excluded in full, and all six confirmation pairs restarted. Screening data and compiled kernels were unchanged. See `confirmation-restart.md` and `confirmation-driver.sh`; the original attempt is preserved remotely.', '']
if ctx.get('profile_allocation',ctx['allocation'])!=ctx['allocation']:
 lines += ['The original allocation ended when its idle owning shell auto-logged out. Bare timing and Nsight capture were already complete. Both SM-profile arms were rerun together on the profile allocation listed above; the incomplete profile comparison was archived and excluded.', '']
# The remote directory name is saved by the raw provenance paths; do not fabricate it.
lines=[x for x in lines if not x.startswith('Remote run directory:')]
provenance=read('source-sha256.json')
raw=provenance['raw_assigned_profiler_csv']
if raw:lines += ['Exact remote run directory: `'+str(Path(raw[0]['path']).parent.parent)+'`.','']
(p/'README.md').write_text('\n'.join(lines)+'\n')
print('Wrote validated report and charts:',p)

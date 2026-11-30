import json
from pathlib import Path
intro=Path('work/report_intro.txt').read_text().strip()
ns='''Nsight findings from the actual capture
This section uses mpk-qwen3-1gpu.nsys-rep from Slurm job 60824163, captured on nid002192 with one NVIDIA A100-SXM4-40GB. The collector was Nsight Systems 2026.2.1 and the Mac viewer is 2026.5.1. It is a separate run from the earlier MPK recorder experiment. CUDA and NVTX tracing were enabled only around inference using cudaProfilerStart/Stop, after model loading and compilation. CPU sampling and context-switch tracing were disabled.
Figure 1 — CUDA streams in NVIDIA Nsight Systems
[IMAGE_GPU]
The screenshot crop shows stream 13 running worker_kernel and stream 14 running scheduler_kernel concurrently. Default stream 7 contains the short prepare_kernel. These are kernel lifetimes; a solid blue bar does not imply every SM or worker is continuously computing. Both long kernels contain internal work or waits invisible at this granularity. The screenshot was captured directly from the open Nsight GUI; only the surrounding unused window space was cropped.
Exact kernel measurements
[TABLE]
All three kernels have one instance in this capture. Durations come from Nsight cuda_gpu_kern_sum; start times, streams, and grid sizes come from cuda_gpu_trace. The table retains nanosecond precision converted to milliseconds. These are measured intervals, not estimates from screenshot pixels.
Overlap calculation and interpretation
Worker interval: [30.039791, 128.036803] ms. Scheduler interval: [30.052655, 128.035427] ms. Their overlap is min(ends) − max(starts) = 97.982772 ms. The scheduler starts 12.864 microseconds after the worker and finishes 1.376 microseconds before it. These offsets describe kernel launches and completion; they are not per-task dispatch latency.
The summed duration is 195.982888 ms, but the span from the first prepare start to the last worker end is 98.046964 ms. Summing overlapping kernels double-counts their shared time. Nsight therefore displays approximately 50% for each long kernel. This does not establish 50% scheduling overhead, a 50/50 allocation of SM cycles, or 50% achievable speedup.
The worker grid has 96 blocks and the scheduler grid has 12 blocks, each with 128 threads. Grid sizes do not by themselves prove one block per SM or measure actual occupancy. The trace confirms separate cooperating persistent kernels in this MPK revision.
Figure 2 — CPU synchronization during GPU execution
[IMAGE_HOST]
This second crop is from the same GUI capture. The NVTX range “MPK inference: prefill + decode” lasts about 98.421 ms. The cudaDeviceSynchronize call spans most of it. Nsight’s CUDA API summary measures that host call at 97.913654 ms (99.8% of recorded CUDA API time). It means the CPU is waiting for submitted GPU work to finish, while the GPU kernels above are active. It does not establish GPU idle time or scheduler overhead. The CUDA-event elapsed result is 98.190109 ms; its boundaries differ from the host NVTX range and from the GPU kernel span.
What we can claim
A dense Qwen3-8B inference ran on one A100. Nsight recorded one preparation kernel and two long, overlapping worker/scheduler kernels. Their ~98 ms lifetimes explain why a top-kernel percentage is insufficient for the proposed scheduling-overhead study. This is a defensible preliminary finding for the midpoint poster.
What this capture cannot establish
It does not contain task-ready, enqueue, worker-start, dependency-signal, or per-block compute intervals. It therefore cannot separate scheduling delay, dependency waits, and task skew, or calculate sum(task durations)/P on its own. The 30.625280 ms gap below comes from the separate MPK recorder run and must not be presented as a Nsight-derived scheduler penalty. No four-GPU communication result, statistical speedup, scheduler redesign, or independent correctness result has been established.
The GUI reports two warnings and fourteen messages. Their detailed contents were not inspected in this GUI session, so this report does not claim a warning-free capture. CPU sampling/context-switch collection was deliberately disabled; detailed CPU scheduling conclusions are outside scope.
Reproducing the Nsight analysis
Terminal 1 — Perlmutter login: use the existing setup and an allocated GPU node to run run-nsight.sh. The script captures inference only and saves the original report, exact commands, logs, output tokens, source diff, and statistics. Do not rerun into the same output basename without choosing a new run directory.
Terminal 1 — Perlmutter, in the saved nsight-run directory, these commands analyze the existing report and do not rerun inference:
nsys stats --report cuda_gpu_kern_sum --format csv mpk-qwen3-1gpu.nsys-rep
nsys stats --report cuda_gpu_trace --format csv mpk-qwen3-1gpu.nsys-rep
nsys stats --report cuda_api_sum --format csv mpk-qwen3-1gpu.nsys-rep
Terminal 2 — Mac, after downloading the run folder: python3 analyze_nsight.py
That script reads kernel-trace-output.txt and writes analysis_summary.json with the exact overlap, kernel span, start/end offsets, and grid sizes. It uses integer nanoseconds until display conversion.
GUI — Open mpk-qwen3-1gpu.nsys-rep in NVIDIA Nsight Systems. In Timeline View, expand CUDA HW to see streams 13, 14, and default stream 7. Compare aligned horizontal bars. Expand Threads → python to see NVTX and CUDA API. The class’s kernel-summary analysis corresponds to cuda_gpu_kern_sum above. The GUI statistics dropdown did not respond during automation; the exact numerical table here uses Nsight’s saved CLI export, not a claimed GUI statistics screenshot.
Evidence and saved locations
Mac results: /Users/ravnoorbedi/Documents/Codex/2026-11-04/the-in-kernel-operating-system-scheduler/outputs/nsight-run
Perlmutter results: /pscratch/sd/r/rb895/team24-mpk/runs/nsight-run
The local and remote .nsys-rep SHA-256 checksums match: 874ea4476e4cebcd228126ee6cc8f26d76c4a1c8684000207ff329df850ff98c.
Numbers: kernel-stats-output.txt, kernel-trace-output.txt, cuda-api-output.txt, nsight-output.json, analysis_summary.json. Screenshots: nsight-timeline.png (full window), nsight-gpu-streams.png and nsight-host-wait.png (crops). Reproduction: run-nsight.sh, analyze_nsight.py, source.patch, commit.txt, capture.log, session.log.
Initial-run evidence ZIP: https://drive.google.com/file/d/1Ac8j21QnjhFUjss6sYyvrbpYcMdpqYr2/view
'''
# Keep the detailed setup and original notes, placing Nsight evidence first.
lines=intro.splitlines()
text='\n'.join(lines[:2])+'\n'+ns+'\n'+'\n'.join(lines[2:])+'\nAppendix — original first-run README.md\nThe following is the original saved Markdown source, retained verbatim as historical evidence. Its Perfetto viewing instruction refers to the earlier recorder artifact; NVIDIA Nsight Systems is the analysis tool for the current capture.\n'+Path('outputs/first-run/README.md').read_text()+'\nAppendix — actual Nsight run script\n'+Path('outputs/nsight-run/run-nsight.sh').read_text()
Path('outputs/nsight-analysis-report.txt').write_text(text)
req=[{'insertText':{'location':{'index':1},'text':text}},{'updateParagraphStyle':{'range':{'startIndex':1,'endIndex':len(text)+1},'paragraphStyle':{'spaceBelow':{'magnitude':6,'unit':'PT'}},'fields':'spaceBelow'}}]
heading_names={s for s in lines if len(s)<85 and not s.startswith(('python','first-run/','Assignment','Mirage','Project-specified','November'))}
heading_names.update(s for s in ns.splitlines() if len(s)<85 and not s.startswith(('[','nsys','Mac','Perlmutter','The ','That ','It ','All ')))
heading_names.update(['Appendix — original first-run README.md','Appendix — actual Nsight run script'])
pos=1
for i,line in enumerate(text.splitlines(True)):
 clean=line.rstrip('\n')
 style='TITLE' if i==0 else 'SUBTITLE' if i==1 else 'HEADING_1' if clean in heading_names else None
 if style:
  req.extend([{'updateParagraphStyle':{'range':{'startIndex':pos,'endIndex':pos+len(clean)},'paragraphStyle':{'namedStyleType':style},'fields':'namedStyleType'}},{'updateTextStyle':{'range':{'startIndex':pos,'endIndex':pos+len(clean)},'textStyle':{'fontSize':{'magnitude':22 if style=='TITLE' else 13 if style=='SUBTITLE' else 18,'unit':'PT'}},'fields':'fontSize'}}])
 pos+=len(line)
Path('work/doc_requests.json').write_text(json.dumps(req))

from pathlib import Path
import json
blocks=[]
def add(style,text,page=False):blocks.append({'style':style,'text':text,'page':page})
add('title','Where does MPK spend its time?')
add('subtitle','Team 24 · Arnav Kaul, Sunny Kim, Ravnoor Bedi, Aadi Singla\nMidpoint study · November 5, 2026 · Advisor: Byungsoo Oh')
add('h1','1. Question and starting hypothesis')
add('body','We are studying scheduler overhead in Mirage Persistent Kernel (MPK), a runtime for dense transformer models. The question is simple: when workers are not computing, are they waiting for the scheduler, or are they waiting for data that an earlier task has not produced? The answer matters because those problems call for different fixes.')
add('h2','What the code suggested')
add('body','MPK divides a model into small tasks, such as pieces of a matrix multiplication. Worker blocks execute these tasks. Scheduler warps process completion events and arrange later work. A dependency is a rule that one task must wait for another task’s output. For example, a linear operation cannot use normalized data until normalization finishes.')
add('body','In the source revision we ran, MPK launches a worker kernel and a scheduler kernel on separate CUDA streams. A stream is an ordered sequence of GPU work; different streams can overlap. Our configuration uses 96 worker blocks and 12 scheduler blocks, each with 128 threads. Those launch sizes do not, by themselves, establish how blocks occupy the GPU’s SMs.')
add('body','The code contains both worker-queue polling and dependency-counter polling. It also places its original compute timer after the dependency wait. This means a worker can remain alive inside the kernel for a long time while doing little compute, and the original compute trace cannot explain all of that waiting.')
add('h2','Our working hypothesis')
add('body','We started with the hypothesis that the in-kernel scheduler and its queues could leave workers idle, especially when the runtime handles many small tasks. The competing explanation was that the task graph itself exposes too little ready work: even a fast scheduler cannot execute a task before its inputs exist. We needed measurements that could distinguish these explanations.')
add('body','An initial single run took about 98 ms. Its internal trace showed a 30.6 ms gap above a simple work-sharing lower bound. We treated that as a question to investigate, not as proof of scheduler cost. The later measurements below replace that single run as our main evidence.')
add('h1','2. Method: from kernels to individual tasks',True)
add('h2','Two tools answer different questions')
add('body','We followed Assignment 1’s NVIDIA Nsight Systems workflow to inspect CUDA kernels, streams, and host calls. Nsight tells us when a kernel starts and ends. It confirmed that MPK’s worker and scheduler kernels run at the same time for about 98 ms. Their roughly 50% shares in the summary divide summed kernel durations; they do not mean scheduling consumes half of inference time.')
add('image','[NSIGHT]')
add('caption','Figure 1. Initial Nsight capture: worker and scheduler bars overlap on separate streams.')
add('body','To see inside those long bars, we extended MPK’s built-in recorder and exported CSV. Each worker records the graph task ID, iteration ID, and dependency event. We added a timed phase around dependency polling and the following block barrier, then retained the separate compute interval. A block barrier waits until the block’s threads reach the same point. We therefore call this phase “dependency wait + barrier,” rather than pure dependency delay.')
add('h2','What we ran')
add('body','We used Qwen3-8B on one Perlmutter A100 with 40 GB of memory. There was one request: “What is 2+2?” The chat template produced 36 input tokens. We capped the sequence at 39 tokens, so the test generated only three output tokens. This is a deliberately short workload, not a realistic full conversation.')
add('body','We ran three modes: an uninstrumented MPK baseline, MPK under Nsight, and MPK with the task recorder enabled. Each process loaded and compiled the model once. We excluded one warmup, then measured five baseline trials, five Nsight trials, and three recorder trials. Before each trial, we reset request, page, and step state outside timing. CUDA events measured prefill plus decode; this is not decode time per token.')
add('h2','How we checked the data')
add('body','Every warmup and measured trial produced the same three token IDs. The demo’s separate PyTorch path produced those IDs too. This is a short output-consistency check, not a full numerical correctness test. For the CSV, we checked paired interval markers, unique task/iteration IDs, matching task types, and complete graph coverage. We also checked that worker phases do not overlap and that every predecessor finishes before its dependent starts.')
add('body','The recorder buffer is bounded and rejects traces marked as overflowed. We clear it before every trial and export only the final measured trial. Thus the detailed timeline below describes one trial; the latency statistics describe repeated trials.')
add('h1','3. Results: the baseline is repeatable',True)
add('body','The five baseline measurements were 97.948, 97.882, 97.878, 97.941, and 97.976 ms. Their small spread supports using about 98 ms as the baseline for this particular workload and GPU allocation.')
add('table','[TIMINGS]')
add('caption','Table 1. Mean and sample standard deviation across measured trials; one warmup excluded per mode.')
add('image','[LATENCY]')
add('caption','Figure 2. Each dot is a measured trial. Orange marks show the mean and sample standard deviation.')
add('body','Baseline and Nsight ran on the same A100. Their means differ by 0.095 ms, about 0.10%, in this small experiment. The recorder trials ran on a different A100, so their higher mean cannot isolate recording overhead precisely from differences between GPU runs.')
add('body','The repeated Nsight export contains five worker/scheduler pairs. Each pair overlaps for almost the scheduler’s entire lifetime. The CPU’s long cudaDeviceSynchronize call means the CPU waits for the GPU to finish; it does not show that the GPU is idle. Nsight supports the overall timing picture, but its solid kernel bars do not explain individual worker waits.')
add('body','The three output IDs are [151667, 198, 32313], the beginning of “<think>\\nOkay”. We did not generate far enough to check the model’s arithmetic answer. The PyTorch path used different timing boundaries, so we compare its output tokens, not its latency.')
add('h1','4. Results: dependencies explain much of the gap',True)
add('body','The final instrumented trace spans 100.580 ms and contains 100,198 compute tasks across seven sequential graph iterations. If all recorded compute work were evenly shared by 96 workers, it would take 68.885 ms. That is W/P: total worker compute time W divided by the number of workers P. It assumes enough ready work is always available.')
add('body','The 31.695 ms difference can be accounted for as 29.257 ms of recorded dependency wait + barrier and 2.438 ms of unclassified time, after dividing aggregate worker time by 96. The unclassified part can include queue idle time, bookkeeping, and startup or shutdown. These are time-accounting categories, not a clean scheduler-overhead breakdown.')
add('body','We then followed the graph’s dependencies using the measured task IDs. The longest chain of compute tasks is the critical path: tasks on that chain must run in order even with unlimited workers. Adding the longest paths across the seven verified sequential iterations gives 96.849 ms. The tighter bound is max(68.885, 96.849) = 96.849 ms, leaving 3.732 ms below the observed span. This calculation holds measured task durations fixed; it is not a promised speedup.')
add('image','[ZOOM]')
add('caption','Figure 3. CSV detail: blue is compute; orange is dependency wait + barrier. One row is one worker.')
add('body','At 74.600 ms, one worker executes embedding while 95 workers wait: eight before normalization and 87 before later linear work. This is a concrete dependency chain, not simply a missing task assignment. It illustrates why idle workers do not automatically imply a slow scheduler. It does not explain every gap in the run.')
add('body','Our conclusion is that dependencies explain much of the apparent overhead in this short dense-model test. Exact scheduler latency remains unresolved: a completion marker is written after the counter update, so a dependent can start before that marker appears. We also still need the assigned SM-profiler integration, more model/batch sizes, multi-GPU runs, and an alternative policy. Nsight warns some CUDA/NVTX events may be missing; the expected five kernel pairs are present, but exhaustive capture completeness is unverified.')
add('h1','Appendix A. Allocation and run setup',True)
add('body','These are the experiment commands we executed, line-wrapped for readability. The full scripts, source changes, console logs, and setup environment are preserved in the evidence ZIP. This appendix describes actual runs; it is not a list of proposed experiments.')
add('h2','Perlmutter login terminal: GPU allocations')
add('code',r'''# First allocation: baseline and Nsight (job 60861987).
salloc -A m4999_g -N1 -C "gpu&hbm40g" -q interactive \
  -n1 -c16 --gpus-per-node=1 -t 01:00:00 \
  srun --ntasks=1 --gpus-per-task=1 bash \
  /pscratch/sd/r/rb895/team24-mpk/runs/repeat-study-20261105-01/run-study.sh \
  /pscratch/sd/r/rb895/team24-mpk/runs/repeat-study-20261105-01 \
  > /pscratch/sd/r/rb895/team24-mpk/runs/repeat-study-20261105-01/session.log 2>&1

# Second allocation: task CSV and PyTorch (job 60862229).
salloc -A m4999_g -N1 -C "gpu&hbm40g" -q interactive \
  -n1 -c16 --gpus-per-node=1 -t 01:00:00 \
  srun --ntasks=1 --gpus-per-task=1 bash \
  /pscratch/sd/r/rb895/team24-mpk/runs/repeat-study-20261105-01/continue-study.sh \
  /pscratch/sd/r/rb895/team24-mpk/runs/repeat-study-20261105-01 \
  > /pscratch/sd/r/rb895/team24-mpk/runs/repeat-study-20261105-01/continuation.log 2>&1''')
add('h2','Inside the GPU run scripts: environment and inputs')
add('code',r'''NSYS=$(command -v nsys)
source "$PSCRATCH/team24-mpk/activate.sh"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$1"
nvidia-smi -q > gpu-environment.txt
python -m pip freeze > environment.txt
"$NSYS" --version > nsight-version.txt
git -C "$MIRAGE_HOME" rev-parse HEAD > commit.txt
git -C "$MIRAGE_HOME" diff > source.patch
args=(--use-mirage --model Qwen/Qwen3-8B \
  --prompt 'What is 2+2?' --max-num-batched-requests 1 \
  --max-num-pages 2 --max-seq-length 39)''')
add('body','The source was pinned to Mirage revision 4d09bbadc465b50e9bc014095305c76d804da421, with the saved study patch applied. Setup fixes covered the optional PyTorch dtype check and GCC selection. The recorder changes added distinct worker/scheduler lanes, task identity, wait timing, and overflow detection. The Python benchmark resets requests and retains every trial’s output and timing.')
add('body','The first allocation stopped after successful baseline and Nsight measurements because a statistics command rejected an older SQLite timestamp. We analyzed that SQLite file directly and used the second allocation for the remaining runs. Both allocations ended; no GPU job was left running.')
add('h1','Appendix B. Measurements and saved evidence',True)
add('h2','Inside the GPU scripts: measured commands')
add('code',r'''# Baseline: one warmup, five measured trials.
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" \
  --benchmark-warmup 1 --benchmark-repeats 5 \
  --save-tokens "$PWD/baseline.json" 2>&1 | tee baseline.log

# Nsight: warmup occurs before capture starts.
MPK_NSYS_CAPTURE=1 "$NSYS" profile --trace=cuda,nvtx \
  --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
  --capture-range-end=stop --output="$PWD/repeated-nsight" \
  python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" \
  --benchmark-warmup 1 --benchmark-repeats 5 \
  --save-tokens "$PWD/nsight.json" 2>&1 | tee nsight.log

# Task-aware CSV: one warmup, three trials; export the last.
python "$MIRAGE_HOME/demo/qwen3/demo.py" "${args[@]}" \
  --benchmark-warmup 1 --benchmark-repeats 3 --profiling \
  --trace-name "$PWD/tasks" --save-tokens "$PWD/instrumented.json" \
  2>&1 | tee instrumented.log

# Separate PyTorch path: compare output tokens only.
python "$MIRAGE_HOME/demo/qwen3/demo.py" --model Qwen/Qwen3-8B \
  --prompt 'What is 2+2?' --max-num-batched-requests 1 \
  --max-num-pages 2 --max-seq-length 39 \
  --save-tokens "$PWD/torch-reference.json" 2>&1 | tee torch-reference.log''')
add('h2','Nsight exports and local CSV analysis')
add('code',r'''# Successful kernel summary in the first allocation.
"$NSYS" stats --report cuda_gpu_kern_sum --format csv \
  repeated-nsight.nsys-rep > nsight-kernel-summary.txt
# The same GPU-trace command on .nsys-rep failed its timestamp check.
# Recovery on the login node used this Nsight executable:
/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/profilers/13.2/Nsight_Systems/bin/nsys \
  stats --report cuda_gpu_trace --format csv \
  /pscratch/sd/r/rb895/team24-mpk/runs/repeat-study-20261105-01/repeated-nsight.sqlite \
  > /pscratch/sd/r/rb895/team24-mpk/runs/repeat-study-20261105-01/nsight-gpu-trace.txt
/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/profilers/13.2/Nsight_Systems/bin/nsys \
  stats --report cuda_api_sum --format csv \
  /pscratch/sd/r/rb895/team24-mpk/runs/repeat-study-20261105-01/repeated-nsight.sqlite \
  > /pscratch/sd/r/rb895/team24-mpk/runs/repeat-study-20261105-01/nsight-api-summary.txt
# Mac terminal, from the local project root:
python3 outputs/repeat-study/analyze_study.py \
  > outputs/repeat-study/analysis-console.txt
work/plot-env/bin/python outputs/repeat-study/plot_study.py''')
add('caption','The analysis uses only Python’s standard library; plotting uses matplotlib. The actual scripts in the ZIP also retain the output-token assertions.')
add('body','Key files: baseline.json, nsight.json, and instrumented.json hold all trials; tasks.csv holds the detailed intervals; summary.json holds the calculations and critical-path task IDs. The .nsys-rep/.sqlite pair and three Nsight exports support the kernel analysis. README.md explains the formulas and validation checks.')
add('body','Evidence ZIP: https://drive.google.com/file/d/1PNOF4-6fAHXa53dT7ZzFJsK3fGgNpUxP/view\nCode sources: github.com/mirage-project/mirage · github.com/leepoly/sm-profiler\nClass tools: github.com/jamalh110/CS5470_Assignment1 · github.com/byungsoo-oh/CS5470_Assignment2')
# Raw strings above use escaped quote characters only for the Python source;
# shell commands must contain ordinary literal quotes.
for b in blocks:
 if b['style']=='code':b['text']=b['text'].replace('\\"','"')
text='';positions=[]
for b in blocks:
 positions.append((1+len(text),b));text+=b['text']+'\n'
Path('outputs/mpk-concise-report.txt').write_text(text)
Path('work/concise_blocks.json').write_text(json.dumps({'text':text,'positions':positions}))
print('Words',len(text.split()),'blocks',len(blocks))

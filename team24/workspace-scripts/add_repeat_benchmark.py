from pathlib import Path
p=Path('work/mirage/python/mirage/mpk/persistent_kernel.py')
s=p.read_text();s=s.replace('        self.launch_func = getattr(mod, "launch_func")','        self.init_request_func = getattr(mod, "init_request_func")\n        self.launch_func = getattr(mod, "launch_func")');p.write_text(s)
p=Path('work/mirage/demo/qwen3/demo.py');s=p.read_text()
s=s.replace('    args = parser.parse_args()','    parser.add_argument("--benchmark-warmup", type=int, default=0)\n    parser.add_argument("--benchmark-repeats", type=int, default=1)\n    args = parser.parse_args()\n    if args.benchmark_warmup < 0 or args.benchmark_repeats < 1:\n        parser.error("benchmark counts must be nonnegative warmup and positive repeats")')
a=s.index('        if capture_nsys:\n',s.index('        capture_nsys ='))
b=s.index('        if trace_buffer is not None:',a)
s=s[:a]+'''        benchmark_trials = []
        expected_trial_tokens = None
        capture_started = False
        try:
            for trial in range(args.benchmark_warmup + args.benchmark_repeats):
                # Reinitialize page allocation, request admission, and steps;
                # launch_persistent_kernel separately resets task/event queues.
                mpk.init_request_func()
                if trace_buffer is not None:
                    trace_buffer.zero_()
                torch.cuda.synchronize()
                measured = trial >= args.benchmark_warmup
                if capture_nsys and measured and not capture_started:
                    torch.cuda.cudart().cudaProfilerStart()
                    capture_started = True
                if capture_nsys and measured:
                    torch.cuda.nvtx.range_push(f"MPK measured trial {trial - args.benchmark_warmup}")
                starter.record()
                mpk()
                ender.record()
                torch.cuda.synchronize()
                run_time = starter.elapsed_time(ender)
                if capture_nsys and measured:
                    torch.cuda.nvtx.range_pop()
                trial_tokens = [tokens[r, prompt_lengths[r].item():step[r].item()+1].tolist()
                                for r in range(total_num_requests)]
                if expected_trial_tokens is None:
                    expected_trial_tokens = trial_tokens
                elif trial_tokens != expected_trial_tokens:
                    raise RuntimeError(f"Output changed in benchmark trial {trial}")
                benchmark_trials.append({"trial": trial, "measured": measured,
                                         "gpu_elapsed_ms": run_time,
                                         "token_ids_by_request": trial_tokens})
                print(f"BENCHMARK trial={trial} measured={measured} gpu_elapsed_ms={run_time:.6f}", flush=True)
        finally:
            if capture_started:
                torch.cuda.cudart().cudaProfilerStop()
            mpk.profiler_tensor = trace_buffer
''' +s[b:]
s=s.replace('            export_to_csv(trace_buffer, stem + ".csv")\n            export_to_perfetto_trace(trace_buffer, stem + ".perfetto-trace")','            export_to_csv(trace_buffer, stem + ".csv")')
# Add trial records only to the MPK result, preserving the torch path.
a=s.index('        # -------- CI dumps outputs',s.index('        benchmark_trials ='))
s=s[:a]+s[a:].replace('                "mode": "mpk",','                "mode": "mpk",\n                "benchmark_trials": benchmark_trials,\n                "timing_scope": "prefill plus decode; resets excluded",',1)
p.write_text(s)

"""Prepare an isolated MPK copy for same-node MPI/NVSHMEM runs."""
import os, pathlib, shutil, json, subprocess
root=pathlib.Path(os.environ['PSCRATCH'])/'team24-mpk'
run=root/'runs'/'multigpu-20261108-01'
run.mkdir(exist_ok=False)
src=run/'source';src.mkdir()
for name in ['include','python','demo']:
    shutil.copytree(root/'mirage'/name,src/name,symlinks=True)
(src/'deps').symlink_to(root/'mirage/deps',target_is_directory=True)
def edit(rel,old,new):
    p=src/rel;s=p.read_text();assert old in s,(rel,old[:80]);p.write_text(s.replace(old,new))
edit('include/mirage/persistent_kernel/persistent_kernel.cuh',
     'global_runtime_config.split_worker_scheduler = true;',
     'global_runtime_config.split_worker_scheduler = (npes == 1);')
edit('include/mirage/persistent_kernel/persistent_kernel.cuh',
     'if (blockIdx.x < config.num_workers) {\n    execute_worker(config);',
     'if (blockIdx.x < config.num_workers) {\n    SM_W_START(0);\n    execute_worker(config);\n    SM_W_END(0);')
# The unmodified profiler indexes physical blockIdx.x. Combined-kernel
# scheduler blocks start after worker blocks, so allocate those indices too.
edit('demo/qwen3/assigned_sm_adapter.py','def create_profiles(workers,scheduler_blocks):',
     'def create_profiles(workers,scheduler_blocks,combined=False):')
edit('demo/qwen3/assigned_sm_adapter.py',
     'scheduler=SmProfiler(scheduler_blocks,4,32768)',
     'scheduler=SmProfiler(scheduler_blocks + (workers if combined else 0),4,32768)\n    scheduler._team24_block_offset = workers if combined else 0')
edit('demo/qwen3/assigned_sm_adapter.py',"'block_id':e.block_id,", "'block_id':e.block_id-getattr(profile, '_team24_block_offset', 0),")
edit('demo/qwen3/demo.py','create_profiles(num_workers, num_schedulers // 4)',
     'create_profiles(num_workers, num_schedulers // 4, combined=world_size > 1)')
edit('demo/qwen3/demo.py','    if args.save_tokens:\n',
     '    if world_size > 1 and args.trace_name:\n        args.trace_name += f".rank{rank}"\n\n    if args.save_tokens:\n')
edit('demo/qwen3/demo.py','                starter.record()\n',
     '                if world_size > 1:\n                    comm.Barrier()\n                starter.record()\n')
edit('demo/qwen3/demo.py',
     '                print(f"BENCHMARK trial={trial} measured={measured} gpu_elapsed_ms={run_time:.6f}", flush=True)',
     '                with open(f"rank{rank}.trials.json", "w") as metric_file:\n                    json.dump({"rank": rank, "world_size": world_size, "trials": benchmark_trials}, metric_file, indent=2)\n                print(f"BENCHMARK trial={trial} measured={measured} gpu_elapsed_ms={run_time:.6f}", flush=True)')
(run/'source-before.patch').write_bytes(subprocess.check_output(['git','-C',str(root/'mirage'),'diff']))
(run/'source-commit.txt').write_bytes(subprocess.check_output(['git','-C',str(root/'mirage'),'rev-parse','HEAD']))
for rel in ['demo/qwen3/demo.py','demo/qwen3/assigned_sm_adapter.py']:
    compile((src/rel).read_text(),str(src/rel),'exec')
print(run,flush=True)

from pathlib import Path
p=Path('work/mirage/include/mirage/persistent_kernel/persistent_kernel.cuh');s=p.read_text();s=s.replace('#include "profiler.h"','#include "profiler.h"\n#include "assigned_sm_hooks.cuh"',1)
s=s.replace('''    if (queue_pos == queue_len) {
      int queue_idx = 0;''','''    if (queue_pos == queue_len) {
      SM_W_START(1); // queue wait and descriptor loading
      int queue_idx = 0;''',1)
s=s.replace('''      queue_len = num_loaded_tasks;
    }
    TaskDesc *task_desc''','''      queue_len = num_loaded_tasks;
      SM_W_END(1);
    }
    TaskDesc *task_desc''',1)
s=s.replace('''    // Make sure task is ready before start execution''','''    SM_W_START(2);
    // Make sure task is ready before start execution''',1)
s=s.replace('''    // Successfully fetched a new task''','''    SM_W_END(2);
    if (task_desc->task_type >= 101 && task_desc->task_type <= 121) {
      SM_W_START(8 + task_desc->task_type - 101);
    }
    if (task_desc->task_type == TASK_BEGIN_TASK_GRAPH) { SM_W_INSTANT(29); }
    // Successfully fetched a new task''',1)
s=s.replace('''    // Trigger event
    if (threadIdx.x == 0) {''','''    if (task_desc->task_type >= 101 && task_desc->task_type <= 121) {
      SM_W_END(8 + task_desc->task_type - 101);
    }
    SM_W_START(3);
    // Trigger event
    if (threadIdx.x == 0) {''',1)
s=s.replace('''    queue_pos += 1;
  }
}

__device__ __forceinline__ void execute_scheduler''','''    SM_W_END(3);
    queue_pos += 1;
  }
}

__device__ __forceinline__ void execute_scheduler''',1)
s=s.replace('''    int const sched_id = blockIdx.x * num_schedulers_per_sm + warp_id + offset;''','''    int const sched_id = blockIdx.x * num_schedulers_per_sm + warp_id + offset;
    SM_S_START(4);''',1)
start=s.index('__device__ __forceinline__ void execute_scheduler')
a=s[:start];b=s[start:]
b=b.replace('''    while (true) {
      while (cur_event_pos''','''    while (true) {
      SM_S_START(5);
      while (cur_event_pos''',1)
b=b.replace('''      // Make sure the schedule queue is not overflow''','''      SM_S_END(5);
      SM_S_START(6);
      // Make sure the schedule queue is not overflow''',1)
b=b.replace('''        return;
      }
      // This is the ending task''','''        SM_S_END(6);
        SM_S_END(4);
        return;
      }
      // This is the ending task''',1)
b=b.replace('''      if (e.event_type == EVENT_END_OF_TASK_GRAPH) {''','''      if (e.event_type == EVENT_END_OF_TASK_GRAPH) {
        SM_S_START(7);''',1)
b=b.replace('''      } else if (e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {''','''        SM_S_END(7);
      } else if (e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {''',1)
b=b.replace('''      cur_event_pos[queue_idx] += 1;
    }''','''      cur_event_pos[queue_idx] += 1;
      SM_S_END(6);
    }''',1)
s=a+b
s=s.replace('''  worker_checker(config);
  execute_worker(config);
}''','''  worker_checker(config);
  SM_W_START(0);
  execute_worker(config);
  SM_W_END(0);
}''',1)
p.write_text(s)
p=Path('work/mirage/python/mirage/mpk/persistent_kernel.py');s=p.read_text();s=s.replace('''    if profiling:
        flags = flags + ["-DMPK_ENABLE_PROFILING"]''','''    if profiling and os.environ.get("TEAM24_ASSIGNED_SM_PROFILER") != "1":
        flags = flags + ["-DMPK_ENABLE_PROFILING"]''',1);p.write_text(s)
p=Path('work/mirage/demo/qwen3/demo.py');s=p.read_text();s=s.replace('''    parser.add_argument("--benchmark-warmup",''','''    parser.add_argument("--assigned-sm-profiler", action="store_true")
    parser.add_argument("--benchmark-warmup",''',1)
s=s.replace('''    if args.benchmark_warmup < 0''','''    if args.assigned_sm_profiler and (args.profiling or not args.use_mirage):
        parser.error("Assigned profiler requires --use-mirage and excludes --profiling")
    if args.benchmark_warmup < 0''',1)
s=s.replace('''        num_workers, num_schedulers = mi.get_configurations_from_gpu(rank)''','''        num_workers, num_schedulers = mi.get_configurations_from_gpu(rank)
        assigned_profiles = None
        if args.assigned_sm_profiler:
            if os.environ.get("TEAM24_ASSIGNED_SM_PROFILER") != "1":
                raise RuntimeError("Assigned-profiler compiler flag/environment missing")
            from assigned_sm_adapter import create_profiles
            assigned_profiles = create_profiles(num_workers, num_schedulers // 4)
            profiler_tensor = assigned_profiles[2]''',1)
s=s.replace('''                if trace_buffer is not None:
                    trace_buffer.zero_()''','''                if args.assigned_sm_profiler:
                    for profiler in assigned_profiles[:2]:
                        profiler.init_buffer()
                elif trace_buffer is not None:
                    trace_buffer.zero_()''',1)
s=s.replace('''        if trace_buffer is not None:
            from mirage.mpk.profiler_persistent''','''        if args.assigned_sm_profiler:
            from assigned_sm_adapter import export_profiles
            export_profiles(assigned_profiles, args.trace_name or "assigned")
        elif trace_buffer is not None:
            from mirage.mpk.profiler_persistent''',1)
p.write_text(s)

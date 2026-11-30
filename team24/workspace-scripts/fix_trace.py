from pathlib import Path
root=Path("work/mirage")
p=root/"include/mirage/persistent_kernel/profiler.h"
s=p.read_text()
a=s.index("#define PROFILER_INIT(")
b=s.index("#define PROFILER_EVENT_START",a)
s=s[:a]+r"""
// Logical lanes span both grids when workers and schedulers launch separately.
#define PROFILER_INIT_LAYOUT(buffer, lane, lanes, writer)                     \
  if ((lane) == 0 && tb::get_thread_idx() == 0) {                              \
    entry.nblocks = (lanes);                                                   \
    entry.ngroups = 1;                                                        \
    (buffer)[0] = entry.raw;                                                   \
  }                                                                           \
  profiler_write_ptr = (buffer) + 1 + (lane);                                  \
  profiler_write_stride = (lanes);                                            \
  profiler_entry_tag_base = tb::encode_tag((lane), 0, 0);                      \
  profiler_write_thread_predicate = (writer);

""" + s[b:]
p.write_text(s)
p=root/"include/mirage/persistent_kernel/persistent_kernel.cuh"
s=p.read_text()
s=s.replace('''PROFILER_INIT(static_cast<uint64_t *>(config.profiler_buffer),
                0,
                1,
                (threadIdx.x % WORKER_NUM_THREADS == 0));''','''PROFILER_INIT_LAYOUT(
      static_cast<uint64_t *>(config.profiler_buffer),
      blockIdx.x,
      config.num_workers + (config.num_local_schedulers +
                            config.num_remote_schedulers) / SCHEDULERS_PER_BLOCK,
      (threadIdx.x % WORKER_NUM_THREADS == 0));''')
s=s.replace('''PROFILER_INIT(
        static_cast<uint64_t *>(config.profiler_buffer), 0, 1, (warp_id == 0));''','''PROFILER_INIT_LAYOUT(
        static_cast<uint64_t *>(config.profiler_buffer),
        config.num_workers + sched_id / SCHEDULERS_PER_BLOCK,
        config.num_workers + num_schedulers / SCHEDULERS_PER_BLOCK,
        (warp_id == 0));''')
assert "PROFILER_INIT(" not in s
p.write_text(s)
p=root/"demo/qwen3/demo.py"
s=p.read_text().replace("3000 * 128, dtype=torch.uint64", "2 * 1024 * 1024, dtype=torch.uint64")
p.write_text(s)

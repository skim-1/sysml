"""Opt-in GPU-scope acquire for same-device dependency counters, FIFO/offline only."""
from pathlib import Path
import os
import sys

root = Path(sys.argv[1])
changes = {}

def one(source, old, new):
    assert source.count(old) == 1, (old, source.count(old))
    return source.replace(old, new, 1)

p = root / 'include/mirage/persistent_kernel/mpk_atoms.cuh'
s = p.read_text()
s += '''
// This path is used only after excluding NVSHMEM dependency events.
// Retain a compiler memory clobber as well as PTX acquire ordering.
__device__ __forceinline__ unsigned long long int
    ld_acquire_local_dependency_u64(unsigned long long int *addr) {
#ifdef MPK_GPU_LOCAL_POLL
  unsigned long long int val;
  asm volatile("ld.acquire.gpu.u64 %0, [%1];"
               : "=l"(val) : "l"(addr) : "memory");
  return val;
#else
  return ld_acquire_sys_u64(addr);
#endif
}
'''
changes[p] = s
p = root / 'include/mirage/persistent_kernel/persistent_kernel.cuh'
s = p.read_text()
s = one(s, '''            actual_counts =
                ld_acquire_sys_u64(&config.all_event_counters[event_index]);''',
'''            actual_counts =
                ld_acquire_local_dependency_u64(&config.all_event_counters[event_index]);''')
s = one(s, '  global_runtime_config.split_worker_scheduler = (npes == 1);',
'''  global_runtime_config.split_worker_scheduler = (npes == 1);
#ifdef MPK_GPU_LOCAL_POLL
#if MPK_QUEUE_POLICY != 0 || !defined(MODE_OFFLINE)
#error "GPU-local dependency polling experiment requires offline FIFO"
#endif
  if (npes < 2 || total_num_requests != 1)
    throw std::invalid_argument("GPU-local polling experiment supports one offline multi-GPU request");
#endif''')
changes[p] = s
p = root / 'python/mirage/mpk/persistent_kernel.py'
s = p.read_text()
s = one(s, 'def _fast_empty_signals():', '''def _gpu_local_poll():
    setting = os.environ.get("MPK_GPU_LOCAL_POLL", "0")
    if setting not in ("0", "1"):
        raise ValueError("MPK_GPU_LOCAL_POLL must be 0 or 1")
    return setting == "1"


def _fast_empty_signals():''')
s = one(s, '        *runtime_defines[runtime_policy],', '''        *runtime_defines[runtime_policy],
        *(["-DMPK_GPU_LOCAL_POLL"] if _gpu_local_poll() else []),''')
s = one(s, '            "fast_empty_signals": _fast_empty_signals(),', '''            "fast_empty_signals": _fast_empty_signals(),
            "gpu_local_poll": _gpu_local_poll(),''')
s = one(s, '        errors = []\n', '''        errors = []
        if saved.get("gpu_local_poll", False) != _gpu_local_poll():
            errors.append("gpu_local_poll: compiled local dependency scope mismatch")
''')
changes[p] = s
for p, content in changes.items():
    temporary = p.with_name(p.name + '.local-scope-tmp')
    temporary.write_text(content)
    os.replace(temporary, p)
print('Opt-in GPU-local dependency acquire installed:', root)

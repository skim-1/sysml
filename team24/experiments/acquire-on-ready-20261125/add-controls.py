"""Apply the deferred-acquire experiment to an isolated study34 source copy."""
from pathlib import Path
import os
import sys

root = Path(sys.argv[1])

def one(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new, 1)

def save(path, text):
    temporary = path.with_name(path.name + '.defer-tmp')
    temporary.write_text(text)
    os.replace(temporary, path)  # Detach hard links before changing anything.

p = root / 'include/mirage/persistent_kernel/mpk_atoms.cuh'
s = one(p.read_text(), '#pragma once', '''#pragma once
#ifndef MPK_DEFERRED_ACQUIRE_MODE
#define MPK_DEFERRED_ACQUIRE_MODE 0
#endif
#if MPK_DEFERRED_ACQUIRE_MODE<0 || MPK_DEFERRED_ACQUIRE_MODE>2
#error "Invalid deferred local acquire mode"
#endif''')
s += '''
// A relaxed value is a hint only. A successful acquire is required to return.
__device__ __forceinline__ unsigned long long
ld_relaxed_sys_local_event_u64(unsigned long long *addr) {
  unsigned long long value;
  asm volatile("ld.relaxed.sys.u64 %0, [%1];"
               : "=l"(value) : "l"(addr) : "memory");
  return value;
}

template <bool SleepOnSuccess>
__device__ __forceinline__ void
wait_local_event_deferred_acquire_u64(unsigned long long *addr,
                                     unsigned long long needed) {
  // Ordinary polling originally skips the entire loop for a zero threshold.
  if (SleepOnSuccess && needed == 0) return;
  unsigned long long actual = ld_acquire_sys_u64(addr);
  if (SleepOnSuccess) __nanosleep(10);
  while (actual < needed) {
    if (!SleepOnSuccess) __nanosleep(10);
    while (ld_relaxed_sys_local_event_u64(addr) < needed) __nanosleep(10);
    // Recheck with acquire; do not authorize computation from the hint.
    actual = ld_acquire_sys_u64(addr);
    if (SleepOnSuccess) __nanosleep(10);
  }
}
'''
save(p, s)

p = root / 'include/mirage/persistent_kernel/persistent_kernel.cuh'
s = one(p.read_text(), '#include "queue_ring_index.h"', '''#include "queue_ring_index.h"
#if MPK_DEFERRED_ACQUIRE_MODE!=0
#if !defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0 || !defined(MPK_EXPLICIT_WORKER_STATE) || !defined(MPK_DYNAMIC_ROLES) || MPK_QUEUE_POLICY!=0 || !defined(MPK_LOCAL_REDUCE_READY) || defined(MPK_FAST_EMPTY_SIGNALS) || defined(MPK_SINGLE_PRODUCER_STORE) || defined(MPK_GPU_LOCAL_POLL) || defined(MPK_SKIP_READY_SLEEP) || MPK_TRIGGER_METADATA_MODE!=0
#error "Deferred acquire requires original guarded zero-lending FIFO"
#endif
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM)
#error "Deferred acquire currently scopes offline NVSHMEM"
#endif
#endif''')
s = one(s, '''        while (ld_acquire_sys_u64(&config.all_event_counters[local_index]) < needed)
          __nanosleep(10);''', '''#if MPK_DEFERRED_ACQUIRE_MODE==2
        wait_local_event_deferred_acquire_u64<false>(
            &config.all_event_counters[local_index], needed);
#else
        while (ld_acquire_sys_u64(&config.all_event_counters[local_index]) < needed)
          __nanosleep(10);
#endif''')
old = '''          while (actual_counts < needed_counts) {
            actual_counts =
                ld_acquire_local_dependency_u64(&config.all_event_counters[event_index]);
#ifdef MPK_SKIP_READY_SLEEP
            if (actual_counts < needed_counts)
#endif
              __nanosleep(10);
          }'''
s = one(s, old, '''#if MPK_DEFERRED_ACQUIRE_MODE!=0
          wait_local_event_deferred_acquire_u64<true>(
              &config.all_event_counters[event_index], needed_counts);
#else
''' + old + '''
#endif''')
save(p, s)

p = root / 'python/mirage/mpk/persistent_kernel.py'
s = one(p.read_text(), 'def _trigger_metadata_mode():', '''def _deferred_acquire_mode():
    raw=os.environ.get("MPK_DEFERRED_ACQUIRE_MODE","0")
    if raw not in ("0","1","2"):raise ValueError("Invalid deferred_acquire_mode")
    mode=int(raw)
    if mode:
        if _identity_control()!="zero_split" or os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":raise ValueError("deferred_acquire_mode requires zero-lending FIFO")
        if not _local_reduce_ready_enabled() or _trigger_metadata_mode() or _single_producer_store() or _fast_empty_signals() or _gpu_local_poll() or _skip_ready_sleep() or _stable_root_assignment() or _zero_static_entry():raise ValueError("deferred_acquire_mode cannot mix with other runtime experiments")
        if os.environ.get("MPK_LOCAL_COUNTER_BITS","64")!="64":raise ValueError("deferred_acquire_mode requires original64-bit counters")
    return mode


def _trigger_metadata_mode():''')
s = one(s, '        *runtime_defines[runtime_policy],', '''        *runtime_defines[runtime_policy],
        "-DMPK_DEFERRED_ACQUIRE_MODE="+str(_deferred_acquire_mode()),''')
s = one(s, '            "trigger_metadata_mode": _trigger_metadata_mode(),', '''            "trigger_metadata_mode": _trigger_metadata_mode(),
            "deferred_acquire_mode": _deferred_acquire_mode(),''')
s = one(s, '        errors = []\n', '''        errors = []
        if saved.get("deferred_acquire_mode",0)!=_deferred_acquire_mode():errors.append("deferred_acquire_mode: incompatible polling protocol")
''')
s = one(s, '  int metadata_mode=MPK_TRIGGER_METADATA_MODE;', '''  PyObject *defer_mode=PyLong_FromLong(MPK_DEFERRED_ACQUIRE_MODE);
  PyDict_SetItemString(result,"compiled_deferred_acquire_mode",defer_mode);Py_DECREF(defer_mode);
  int metadata_mode=MPK_TRIGGER_METADATA_MODE;''')
save(p, s)
print('Applied deferred acquire prototype', root)

from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 t=p.with_name(p.name+'.backoff-tmp');t.write_text(s);os.replace(t,p)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _trigger_metadata_mode():','''def _dependency_backoff_mode():
    raw=os.environ.get("MPK_DEPENDENCY_BACKOFF_MODE","0")
    if raw not in ("0","1","2","3","4"):raise ValueError("Invalid dependency_backoff_mode")
    mode=int(raw)
    if mode:
        if _identity_control()!="zero_split" or os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":
            raise ValueError("dependency_backoff_mode requires zero-lending FIFO")
        if not _local_reduce_ready_enabled() or _trigger_metadata_mode() or _single_producer_store() or _fast_empty_signals() or _gpu_local_poll() or _skip_ready_sleep():
            raise ValueError("dependency_backoff_mode cannot mix with other polling experiments")
    return mode


def _trigger_metadata_mode():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        "-DMPK_DEPENDENCY_BACKOFF_MODE="+str(_dependency_backoff_mode()),''')
s=one(s,'            "trigger_metadata_mode": _trigger_metadata_mode(),','''            "trigger_metadata_mode": _trigger_metadata_mode(),
            "dependency_backoff_mode": _dependency_backoff_mode(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("dependency_backoff_mode",0)!=_dependency_backoff_mode():
            errors.append("dependency_backoff_mode: compiled wait policy mismatch")
''')
s=one(s,'  int metadata_mode=MPK_TRIGGER_METADATA_MODE;','''  PyObject *backoff_proof=Py_BuildValue("(iii)",MPK_DEPENDENCY_BACKOFF_MODE,
      static_cast<int>(mpk_backoff::initial_delay),static_cast<int>(mpk_backoff::maximum_delay));
  PyDict_SetItemString(result,"compiled_dependency_backoff",backoff_proof);Py_DECREF(backoff_proof);
  int metadata_mode=MPK_TRIGGER_METADATA_MODE;''');save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text();s=one(s,'#include "queue_ring_index.h"','#include "queue_ring_index.h"\n#include "poll_backoff.h"')
s=one(s,'''        } else {
          while (actual_counts < needed_counts) {
            actual_counts =
                ld_acquire_local_dependency_u64(&config.all_event_counters[event_index]);
#ifdef MPK_SKIP_READY_SLEEP
            if (actual_counts < needed_counts)
#endif
              __nanosleep(10);
          }
        }''','''        } else {
#if MPK_DEPENDENCY_BACKOFF_MODE!=0
          EventCounter previous_count=~0ull;
          unsigned failed_delay=mpk_backoff::initial_delay;
#endif
          while (actual_counts < needed_counts) {
            actual_counts =
                ld_acquire_local_dependency_u64(&config.all_event_counters[event_index]);
#if MPK_DEPENDENCY_BACKOFF_MODE!=0
            if(actual_counts<needed_counts) {
              unsigned delay=mpk_backoff::next_delay(actual_counts,previous_count,failed_delay);
              if(delay) __nanosleep(delay);
            } else {
              // Retain the original successful-check sleep to isolate failures.
              __nanosleep(10);
            }
#else
#ifdef MPK_SKIP_READY_SLEEP
            if (actual_counts < needed_counts)
#endif
              __nanosleep(10);
#endif
          }
        }''');save(p,s)
print('Applied failed-check backoff policy',root)

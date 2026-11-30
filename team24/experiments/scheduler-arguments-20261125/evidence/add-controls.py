from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 t=p.with_name(p.name+'.schedarg-tmp');t.write_text(s);os.replace(t,p)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _trigger_metadata_mode():','''def _scheduler_argument_mode():
    raw=os.environ.get("MPK_SCHEDULER_ARGUMENT_MODE","0")
    if raw not in ("0","1","2","3"):raise ValueError("Invalid scheduler_argument_mode")
    mode=int(raw)
    if mode:
        if _identity_control()!="zero_split" or os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":
            raise ValueError("scheduler_argument_mode requires zero-lending FIFO")
        if not _local_reduce_ready_enabled() or _trigger_metadata_mode() or _single_producer_store() or _fast_empty_signals() or _gpu_local_poll() or _zero_static_entry():
            raise ValueError("scheduler_argument_mode cannot mix with other runtime experiments")
    return mode


def _trigger_metadata_mode():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        "-DMPK_SCHEDULER_ARGUMENT_MODE="+str(_scheduler_argument_mode()),''')
s=one(s,'            "trigger_metadata_mode": _trigger_metadata_mode(),','''            "trigger_metadata_mode": _trigger_metadata_mode(),
            "scheduler_argument_mode": _scheduler_argument_mode(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("scheduler_argument_mode",0)!=_scheduler_argument_mode():
            errors.append("scheduler_argument_mode: compiled scheduler ABI mismatch")
''')
s=one(s,'  int metadata_mode=MPK_TRIGGER_METADATA_MODE;','''  PyObject *arg_proof=Py_BuildValue("(iiii)",MPK_SCHEDULER_ARGUMENT_MODE,
      static_cast<int>(std::is_reference<MpkSchedulerArgument>::value),
      static_cast<int>(MPK_SCHEDULER_ARGUMENT_MODE==3),static_cast<int>(sizeof(RuntimeConfig)));
  PyDict_SetItemString(result,"compiled_scheduler_argument_mode",arg_proof);Py_DECREF(arg_proof);
  int metadata_mode=MPK_TRIGGER_METADATA_MODE;''');save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'#include "queue_ring_index.h"','''#include "queue_ring_index.h"
#include <type_traits>
#ifndef MPK_SCHEDULER_ARGUMENT_MODE
#define MPK_SCHEDULER_ARGUMENT_MODE 0
#endif
#if MPK_SCHEDULER_ARGUMENT_MODE<0 || MPK_SCHEDULER_ARGUMENT_MODE>3
#error "Invalid scheduler argument mode"
#endif
#if MPK_SCHEDULER_ARGUMENT_MODE>0
#if !defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0 || !defined(MPK_EXPLICIT_WORKER_STATE) || MPK_QUEUE_POLICY!=0 || defined(MPK_ZERO_STATIC_ENTRY)
#error "Scheduler argument specialization requires original zero-lending FIFO entry"
#endif
#define MPK_ARGUMENT_SCHEDULER_INLINE __noinline__
#else
#define MPK_ARGUMENT_SCHEDULER_INLINE __forceinline__
#endif
#if MPK_SCHEDULER_ARGUMENT_MODE>=2
using MpkSchedulerArgument=RuntimeConfig const&;
#else
using MpkSchedulerArgument=RuntimeConfig;
#endif
static_assert(std::is_reference<MpkSchedulerArgument>::value==(MPK_SCHEDULER_ARGUMENT_MODE>=2),"Scheduler argument type mismatch");
#if MPK_SCHEDULER_ARGUMENT_MODE==3
#define MPK_SCHEDULER_KERNEL_PARAMETER const __grid_constant__ RuntimeConfig config
#else
#define MPK_SCHEDULER_KERNEL_PARAMETER RuntimeConfig config
#endif''')
s=one(s,'__device__ __forceinline__ void execute_scheduler(RuntimeConfig config,','__device__ MPK_ARGUMENT_SCHEDULER_INLINE void execute_scheduler(MpkSchedulerArgument config,')
s=one(s,'1) void persistent_kernel(RuntimeConfig config)', '1) void persistent_kernel(MPK_SCHEDULER_KERNEL_PARAMETER)');save(p,s)
print('Applied scheduler argument modes',root)

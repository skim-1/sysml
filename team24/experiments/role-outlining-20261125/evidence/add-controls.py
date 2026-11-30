from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 t=p.with_name(p.name+'.outline-tmp');t.write_text(s);os.replace(t,p)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _trigger_metadata_mode():','''def _role_outline_mask():
    raw=os.environ.get("MPK_ROLE_OUTLINE_MASK","0")
    if raw not in ("0","1","2","3"):raise ValueError("Invalid role_outline_mask")
    mode=int(raw)
    if mode:
        if _identity_control()!="zero_split" or os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":
            raise ValueError("role_outline_mask requires zero-lending FIFO")
        if not _local_reduce_ready_enabled() or _trigger_metadata_mode() or _single_producer_store() or _fast_empty_signals() or _gpu_local_poll() or _zero_static_entry():
            raise ValueError("role_outline_mask cannot mix with other runtime experiments")
    return mode


def _trigger_metadata_mode():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        "-DMPK_ROLE_OUTLINE_MASK="+str(_role_outline_mask()),''')
s=one(s,'            "trigger_metadata_mode": _trigger_metadata_mode(),','''            "trigger_metadata_mode": _trigger_metadata_mode(),
            "role_outline_mask": _role_outline_mask(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("role_outline_mask",0)!=_role_outline_mask():
            errors.append("role_outline_mask: compiled function-boundary mismatch")
''')
s=one(s,'  int metadata_mode=MPK_TRIGGER_METADATA_MODE;','''  PyObject *outline_proof=PyLong_FromLong(MPK_ROLE_OUTLINE_MASK);
  PyDict_SetItemString(result,"compiled_role_outline_mask",outline_proof);Py_DECREF(outline_proof);
  int metadata_mode=MPK_TRIGGER_METADATA_MODE;''');save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'#include "queue_ring_index.h"','''#include "queue_ring_index.h"
#ifndef MPK_ROLE_OUTLINE_MASK
#define MPK_ROLE_OUTLINE_MASK 0
#endif
#if MPK_ROLE_OUTLINE_MASK<0 || MPK_ROLE_OUTLINE_MASK>3
#error "Invalid role outline mask"
#endif
#if MPK_ROLE_OUTLINE_MASK!=0
#if !defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0 || !defined(MPK_EXPLICIT_WORKER_STATE) || MPK_QUEUE_POLICY!=0 || defined(MPK_ZERO_STATIC_ENTRY)
#error "Role outlining requires the original zero-lending FIFO entry"
#endif
#endif
#if (MPK_ROLE_OUTLINE_MASK&1)!=0
#define MPK_LENDER_INLINE __noinline__
#else
#define MPK_LENDER_INLINE __forceinline__
#endif
#if (MPK_ROLE_OUTLINE_MASK&2)!=0
#define MPK_SCHEDULER_INLINE __noinline__
#else
#define MPK_SCHEDULER_INLINE __forceinline__
#endif''')
s=one(s,'__device__ __forceinline__ void execute_scheduler(RuntimeConfig config,','__device__ MPK_SCHEDULER_INLINE void execute_scheduler(RuntimeConfig config,');save(p,s)
p=root/'include/mirage/persistent_kernel/dynamic_roles.cuh';s=p.read_text();s=one(s,'__device__ __forceinline__ void execute_lending_scheduler(','__device__ MPK_LENDER_INLINE void execute_lending_scheduler(');save(p,s)
print('Applied role outline controls',root)

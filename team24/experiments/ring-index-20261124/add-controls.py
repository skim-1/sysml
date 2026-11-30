from pathlib import Path
import os,re,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 t=p.with_name(p.name+'.ring-tmp');t.write_text(s);os.replace(t,p)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _single_local_queue():','''def _ring_index_mask():
    v=os.environ.get("MPK_RING_INDEX_MASK","0")
    if v not in ("0","1","2","3"):raise ValueError("Invalid ring index mask")
    if v!="0":
        if os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":raise ValueError("Ring experiment requires FIFO")
        if os.environ.get("MPK_RUNTIME_POLICY","fifo")!="fifo" and _identity_control()!="zero_split":
            raise ValueError("Ring experiment requires FIFO or zero_split")
    return int(v)


def _single_local_queue():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *(["-DMPK_RING_INDEX_MASK="+str(_ring_index_mask())] if _ring_index_mask() else []),''')
s=one(s,'            "queue_prefetch_cap": _queue_prefetch_cap(),','''            "queue_prefetch_cap": _queue_prefetch_cap(),
            "ring_index_mask": _ring_index_mask(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("ring_index_mask",0)!=_ring_index_mask():
            errors.append("ring_index_mask: compiled queue index mismatch")
''')
s=one(s,'  PyObject *result = PyDict_New();\n','''  PyObject *result = PyDict_New();
  PyObject *ring=PyLong_FromLong(MPK_RING_INDEX_MASK);
  PyDict_SetItemString(result,"compiled_ring_index_mask",ring);
  Py_DECREF(ring);
''');save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'__device__ __forceinline__ bool is_termination_event(','''#ifndef MPK_RING_INDEX_MASK
#define MPK_RING_INDEX_MASK 0
#endif
#if MPK_RING_INDEX_MASK < 0 || MPK_RING_INDEX_MASK > 3
#error "Invalid ring index scope mask"
#endif
#include "queue_ring_index.h"
__device__ __forceinline__ bool is_termination_event(''')
pat=r'\(next_task_pos\[queue_idx\] \+ threadIdx\.x\) %\s*config\.per_worker_queue_len'
s,n=re.subn(pat,'mpk_ring::index<(MPK_RING_INDEX_MASK&1)!=0>(next_task_pos[queue_idx]+threadIdx.x, config.per_worker_queue_len)',s);assert n==1,n
pat=r'\b(last_task_id|last_event_id|last_event_pos|cur_event_pos\[queue_idx\])\s*%\s*config\.per_(worker|sched)_queue_len'
def repl(m):
 var,kind=m.groups();bit=1 if kind=='worker' else 2
 return f'mpk_ring::index<(MPK_RING_INDEX_MASK&{bit})!=0>({var},config.per_{kind}_queue_len)'
s,n=re.subn(pat,repl,s);assert n==7,n
s=one(s,'  global_runtime_config.per_sched_queue_len = 4096;','''  global_runtime_config.per_sched_queue_len = 4096;
#if MPK_RING_INDEX_MASK
  if(!mpk_ring::power_of_two(global_runtime_config.per_worker_queue_len) ||
     !mpk_ring::power_of_two(global_runtime_config.per_sched_queue_len))
    throw std::invalid_argument("Ring masking requires power-of-two queue capacities");
#endif''')
save(p,s);print('Applied ring index controls: eight runtime queue index sites')

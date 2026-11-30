from pathlib import Path
import sys,os
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 tmp=p.with_name(p.name+'.coop-tmp');tmp.write_text(s);os.replace(tmp,p)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _single_local_queue():','''def _cooperative_dispatch_batch():
    v=os.environ.get("MPK_COOPERATIVE_DISPATCH","0")
    if v not in ("0","32","128"):raise ValueError("Invalid cooperative dispatch batch")
    if v!="0":
        if os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":raise ValueError("Cooperative dispatch requires FIFO")
        if os.environ.get("MPK_RUNTIME_POLICY","fifo")!="fifo" and _identity_control()!="zero_split":
            raise ValueError("Cooperative dispatch requires FIFO or zero_split")
        if os.environ.get("MPK_QUEUE_PUBLISH_BATCH","0")!="0":raise ValueError("Separate queue publication option is unsupported")
    return int(v)


def _cooperative_dispatch_writers():
    v=os.environ.get("MPK_DISPATCH_WRITERS","1")
    if v not in ("1","32"):raise ValueError("Invalid cooperative dispatch writer count")
    if not _cooperative_dispatch_batch() and v!="1":raise ValueError("Writer count requires cooperative dispatch")
    return int(v)


def _single_local_queue():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *(["-DMPK_COOPERATIVE_DISPATCH="+str(_cooperative_dispatch_batch()),
           "-DMPK_DISPATCH_WRITERS="+str(_cooperative_dispatch_writers())] if _cooperative_dispatch_batch() else []),''')
s=one(s,'            "queue_prefetch_cap": _queue_prefetch_cap(),','''            "queue_prefetch_cap": _queue_prefetch_cap(),
            "cooperative_dispatch_batch": _cooperative_dispatch_batch(),
            "cooperative_dispatch_writers": _cooperative_dispatch_writers(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("cooperative_dispatch_batch",0)!=_cooperative_dispatch_batch():
            errors.append("cooperative_dispatch_batch: compiled dispatch mismatch")
        if saved.get("cooperative_dispatch_writers",1)!=_cooperative_dispatch_writers():
            errors.append("cooperative_dispatch_writers: compiled dispatch mismatch")
''')
s=one(s,'  PyObject *result = PyDict_New();\n','''  PyObject *result = PyDict_New();
  int dispatch_batch=0,dispatch_writers=1;
#ifdef MPK_COOPERATIVE_DISPATCH
  dispatch_batch=MPK_COOPERATIVE_DISPATCH;
  dispatch_writers=MPK_DISPATCH_WRITERS;
#endif
  PyObject *dispatch=Py_BuildValue("(ii)",dispatch_batch,dispatch_writers);
  PyDict_SetItemString(result,"compiled_scheduler_dispatch",dispatch);
  Py_DECREF(dispatch);
''')
save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'__device__ __forceinline__ void execute_scheduler(RuntimeConfig config,','''#ifdef MPK_COOPERATIVE_DISPATCH
#include "cooperative_dispatch.cuh"
#else
__device__ __forceinline__ void execute_scheduler(RuntimeConfig config,''')
s=one(s,'\n#ifdef MPK_DYNAMIC_ROLES\n#include "dynamic_roles.cuh"','\n#endif // MPK_COOPERATIVE_DISPATCH\n#ifdef MPK_DYNAMIC_ROLES\n#include "dynamic_roles.cuh"')
s=one(s,'''#ifdef MPK_SINGLE_LOCAL_QUEUE
#if !defined(MODE_OFFLINE)''','''#ifdef MPK_COOPERATIVE_DISPATCH
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM) || MPK_QUEUE_POLICY!=0 || defined(MPK_STATIC_DISPATCH_ORDER)
#error "Cooperative dispatch supports offline multi-GPU FIFO without static reordering"
#endif
#if defined(MPK_DYNAMIC_ROLES) && (!defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0)
#error "Cooperative dispatch requires zero borrowers"
#endif
  if(npes<2 || total_num_requests!=1 || num_remote_schedulers!=0 ||
     num_local_schedulers<=0 || num_workers<num_local_schedulers ||
     (num_workers+num_local_schedulers-1)/num_local_schedulers>MAX_WORKER_PER_SCHEDULER)
    throw std::invalid_argument("Unsupported cooperative dispatch worker partition");
  for(auto const &event:all_events) {
    if(event.event_type!=EVENT_EMPTY && event.event_type!=EVENT_LAUNCH_DEPENDENT_TASKS &&
       event.event_type!=EVENT_END_OF_TASK_GRAPH && event.event_type!=EVENT_TERMINATION)
      throw std::invalid_argument("Unsupported cooperative dispatch event type");
  }
#endif
#ifdef MPK_SINGLE_LOCAL_QUEUE
#if !defined(MODE_OFFLINE)''')
save(p,s)
print('Applied guarded cooperative scheduler and compiled-cache witnesses:',root)

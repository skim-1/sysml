from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 t=p.with_name(p.name+'.single-tmp');t.write_text(s);os.replace(t,p)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _ring_index_mask():','''def _single_producer_store():
    v=os.environ.get("MPK_SINGLE_PRODUCER_STORE","0")
    if v not in ("0","1"):raise ValueError("Invalid single-producer store setting")
    if v=="1":
        if os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":raise ValueError("Single store requires FIFO")
        if os.environ.get("MPK_RUNTIME_POLICY","fifo")!="fifo" and _identity_control()!="zero_split":raise ValueError("Single store requires FIFO or zero_split")
        if not _local_reduce_ready_enabled():raise ValueError("Single store requires the local-reduction guard")
        if os.environ.get("MPK_FAST_EMPTY_SIGNALS","0")!="0":raise ValueError("Separate empty-signal fast path is unsupported")
    return int(v)


def _ring_index_mask():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *(["-DMPK_SINGLE_PRODUCER_STORE"] if _single_producer_store() else []),''')
s=one(s,'            "queue_prefetch_cap": _queue_prefetch_cap(),','''            "queue_prefetch_cap": _queue_prefetch_cap(),
            "single_producer_store": _single_producer_store(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("single_producer_store",0)!=_single_producer_store():
            errors.append("single_producer_store: compiled signaling mismatch")
''')
s=one(s,'  PyObject *result = PyDict_New();\n','''  PyObject *result = PyDict_New();
  int single_store=0;unsigned long long proven_events=0;
#ifdef MPK_SINGLE_PRODUCER_STORE
  single_store=1;proven_events=host_single_producer_store_count;
#endif
  PyObject *proof=Py_BuildValue("(iK)",single_store,proven_events);
  PyDict_SetItemString(result,"compiled_single_store_proof",proof);Py_DECREF(proof);
''');save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'__device__ __forceinline__ bool is_termination_event(','''#ifdef MPK_SINGLE_PRODUCER_STORE
#include "single_store_proof.h"
static unsigned long long host_single_producer_store_count=0;
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM) || !defined(MPK_LOCAL_REDUCE_READY) || MPK_QUEUE_POLICY!=0 || defined(MPK_FAST_EMPTY_SIGNALS)
#error "Single-store experiment requires guarded offline multi-GPU FIFO"
#endif
#if defined(MPK_DYNAMIC_ROLES) && (!defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0)
#error "Single-store experiment requires zero borrowers"
#endif
#endif
__device__ __forceinline__ bool is_termination_event(''')
old='''        EventCounter count = atom_add_release_gpu_u64(
            &config.all_event_counters[event_index], 1);
        int num_triggers = config.all_event_num_triggers[event_index];'''
new='''#ifdef MPK_SINGLE_PRODUCER_STORE
        if(event_index!=1 && event_index!=static_cast<size_t>(config.num_events-1) &&
           config.all_event_num_triggers[event_index]==1) {
          // The host proof orders the sole producer before local pass end.
          st_release_gpu_u64(&config.all_event_counters[event_index],
                            get_task_iteration_num(task_ids[queue_pos]));
        } else {
#endif
'''+old
s=one(s,old,new)
s=one(s,'#ifdef MPK_FAST_EMPTY_SIGNALS\n        }\n#endif\n      } else {','#ifdef MPK_SINGLE_PRODUCER_STORE\n        }\n#endif\n#ifdef MPK_FAST_EMPTY_SIGNALS\n        }\n#endif\n      } else {')
s=one(s,'  size_t local_dependency_bytes = local_dependencies.size()*sizeof(EventId);','''#ifdef MPK_SINGLE_PRODUCER_STORE
  if(npes<2 || total_num_requests!=1 || num_remote_schedulers!=0)
    throw std::invalid_argument("Single-store experiment requires one offline multi-GPU request");
  host_single_producer_store_count=mpk_single_store::validate(all_fulltasks,all_events,local_dependencies,mype);
  if(host_single_producer_store_count==0)throw std::invalid_argument("No proven single-producer events");
#endif
  size_t local_dependency_bytes = local_dependencies.size() * sizeof(EventId);''')
save(p,s);print('Applied guarded single-producer release stores:',root)

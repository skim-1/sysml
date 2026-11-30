from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 t=p.with_name(p.name+'.global-tmp');t.write_text(s);os.replace(t,p)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _trigger_metadata_mode():','''def _global_event_ops_mask():
    raw=os.environ.get("MPK_GLOBAL_EVENT_OPS_MASK","0")
    if raw not in ("0","1","2","3"):raise ValueError("Invalid global_event_ops_mask")
    mode=int(raw)
    if mode:
        if _identity_control()!="zero_split" or os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":
            raise ValueError("global_event_ops_mask requires zero-lending FIFO")
        if not _local_reduce_ready_enabled() or _trigger_metadata_mode() or _single_producer_store() or _fast_empty_signals() or _gpu_local_poll():
            raise ValueError("global_event_ops_mask does not mix with other counter experiments")
    return mode


def _trigger_metadata_mode():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        "-DMPK_GLOBAL_EVENT_OPS_MASK="+str(_global_event_ops_mask()),''')
s=one(s,'            "trigger_metadata_mode": _trigger_metadata_mode(),','''            "trigger_metadata_mode": _trigger_metadata_mode(),
            "global_event_ops_mask": _global_event_ops_mask(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("global_event_ops_mask",0)!=_global_event_ops_mask():
            errors.append("global_event_ops_mask: compiled address-space mismatch")
''')
s=one(s,'  int metadata_mode=MPK_TRIGGER_METADATA_MODE;','''  int global_mask=MPK_GLOBAL_EVENT_OPS_MASK;
  int global_memory_type=0;
#if MPK_GLOBAL_EVENT_OPS_MASK!=0
  global_memory_type=host_global_event_memory_type;
#endif
  PyObject *global_proof=Py_BuildValue("(ii)",global_mask,global_memory_type);
  PyDict_SetItemString(result,"compiled_global_event_ops",global_proof);Py_DECREF(global_proof);
  int metadata_mode=MPK_TRIGGER_METADATA_MODE;''');save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'#include "queue_ring_index.h"','#include "queue_ring_index.h"\n#include "global_event_ops.cuh"')
s=one(s,'''        EventCounter count = atom_add_release_gpu_u64(
            &config.all_event_counters[event_index], 1);''','''#if (MPK_GLOBAL_EVENT_OPS_MASK&1)!=0
        EventCounter count = mpk_global_event_add_release_gpu(
            &config.all_event_counters[event_index], 1);
#else
        EventCounter count = atom_add_release_gpu_u64(
            &config.all_event_counters[event_index], 1);
#endif''')
s=one(s,'''        while (ld_acquire_sys_u64(&config.all_event_counters[local_index]) < needed)''','''#if (MPK_GLOBAL_EVENT_OPS_MASK&2)!=0
        while (mpk_global_event_load_acquire_sys(&config.all_event_counters[local_index]) < needed)
#else
        while (ld_acquire_sys_u64(&config.all_event_counters[local_index]) < needed)
#endif''')
s=one(s,'''            actual_counts =
                ld_acquire_local_dependency_u64(&config.all_event_counters[event_index]);''','''            actual_counts =
#if (MPK_GLOBAL_EVENT_OPS_MASK&2)!=0
                mpk_global_event_load_acquire_sys(&config.all_event_counters[event_index]);
#else
                ld_acquire_local_dependency_u64(&config.all_event_counters[event_index]);
#endif''')
s=one(s,'''  global_runtime_config.all_event_num_triggers =
      gpu_malloc<int>(all_events.size() * sizeof(int));''','''#if MPK_GLOBAL_EVENT_OPS_MASK!=0
  cudaPointerAttributes counter_attributes;
  CUDA_CHECK(cudaPointerGetAttributes(&counter_attributes,global_runtime_config.all_event_counters));
  host_global_event_memory_type=static_cast<int>(counter_attributes.type);
  if(counter_attributes.type!=cudaMemoryTypeDevice ||
     (reinterpret_cast<uintptr_t>(global_runtime_config.all_event_counters)&7)!=0)
    throw std::invalid_argument("Event counter address is not aligned device-global memory");
#endif
  global_runtime_config.all_event_num_triggers =
      gpu_malloc<int>(all_events.size() * sizeof(int));''')
save(p,s);print('Applied explicit-global event operations:',root)

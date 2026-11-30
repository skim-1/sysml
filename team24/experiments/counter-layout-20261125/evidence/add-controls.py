from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 temp=p.with_name(p.name+'.counter-tmp');temp.write_text(s);os.replace(temp,p)
p=root/'include/mirage/persistent_kernel/runtime_header.h';s=p.read_text();s=one(s,'#include "queue_policy.h"','#include "queue_policy.h"\n#include "counter_layout.h"');s=one(s,'  EventCounter *all_event_counters;','  mpk_counter::Storage all_event_counters;');save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text();s=one(s,'#include "queue_ring_index.h"','''#include "queue_ring_index.h"
#if MPK_COUNTER_LAYOUT>0
#if !defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0 || !defined(MPK_EXPLICIT_WORKER_STATE) || MPK_QUEUE_POLICY!=0 || defined(MPK_ZERO_STATIC_ENTRY) || defined(MPK_STABLE_ROOT_ASSIGNMENT) || !defined(MPK_LOCAL_REDUCE_READY)
#error "Counter layout experiment requires original zero-lending guarded FIFO"
#endif
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM)
#error "Counter layout experiment supports offline NVSHMEM only"
#endif
#endif''');s=one(s,'gpu_malloc<EventCounter>(all_events.size() * sizeof(EventCounter));','gpu_malloc<EventCounter>(mpk_counter::capacity(all_events.size()) * sizeof(EventCounter));');save(p,s)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text();s=one(s,'def _trigger_metadata_mode():','''def _counter_layout_mode():
    raw=os.environ.get("MPK_COUNTER_LAYOUT","0")
    if raw not in ("0","1","2","3"):raise ValueError("Invalid counter_layout_mode")
    mode=int(raw)
    if mode:
        if _identity_control()!="zero_split" or os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":
            raise ValueError("counter_layout_mode requires zero-lending FIFO")
        if not _local_reduce_ready_enabled() or _trigger_metadata_mode() or _single_producer_store() or _fast_empty_signals() or _gpu_local_poll() or _skip_ready_sleep() or _stable_root_assignment() or _zero_static_entry():
            raise ValueError("counter_layout_mode cannot mix with ordering,entry or polling experiments")
    return mode


def _trigger_metadata_mode():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        "-DMPK_COUNTER_LAYOUT="+str(_counter_layout_mode()),''')
s=one(s,'            "trigger_metadata_mode": _trigger_metadata_mode(),','''            "trigger_metadata_mode": _trigger_metadata_mode(),
            "counter_layout_mode": _counter_layout_mode(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("counter_layout_mode",0)!=_counter_layout_mode():
            errors.append("counter_layout_mode: incompatible physical event counter indexing")
''')
s=one(s,'#include <Python.h>\n','#include <Python.h>\n#include <cstring>\n')
s=one(s,'  int metadata_mode=MPK_TRIGGER_METADATA_MODE;','''  PyObject *counter_layout_proof=Py_BuildValue("(iiKKKK)",MPK_COUNTER_LAYOUT,global_runtime_config.num_events,
      static_cast<unsigned long long>(mpk_counter::capacity(global_runtime_config.num_events)),
      static_cast<unsigned long long>(sizeof(mpk_counter::Storage)),
      static_cast<unsigned long long>(sizeof(RuntimeConfig)),
      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(mpk_counter::raw(global_runtime_config.all_event_counters))%128));
  PyDict_SetItemString(result,"compiled_counter_layout",counter_layout_proof);Py_DECREF(counter_layout_proof);
  int metadata_mode=MPK_TRIGGER_METADATA_MODE;''')
s=one(s,'''  if (std::string(name) == "__event_counters") {
    pointer = global_runtime_config.all_event_counters;
    bytes = global_runtime_config.num_events * sizeof(unsigned long long);
''','''  if (std::string(name) == "__event_counters") {
#if MPK_COUNTER_LAYOUT!=0
    // Untimed diagnostic export retains logical event ordering for the same
    // counter oracle used by the original implementation.
    const size_t count=global_runtime_config.num_events;
    std::vector<mpk_counter::Counter> physical(mpk_counter::capacity(count));
    cudaError_t error=cudaMemcpy(physical.data(),mpk_counter::raw(global_runtime_config.all_event_counters),physical.size()*sizeof(mpk_counter::Counter),cudaMemcpyDeviceToHost);
    if(error!=cudaSuccess) {PyErr_SetString(PyExc_RuntimeError,cudaGetErrorString(error));return NULL;}
    PyObject *data=PyBytes_FromStringAndSize(NULL,count*sizeof(mpk_counter::Counter));
    if(!data) return NULL;
    for(size_t i=0;i<count;++i) std::memcpy(PyBytes_AS_STRING(data)+i*sizeof(mpk_counter::Counter),&physical[mpk_counter::index(i)],sizeof(mpk_counter::Counter));
    return data;
#else
    pointer = global_runtime_config.all_event_counters;
    bytes = global_runtime_config.num_events * sizeof(unsigned long long);
#endif
''');save(p,s)
header=Path(__file__).with_name('counter_layout.h');save(root/'include/mirage/persistent_kernel/counter_layout.h',header.read_text());print('Applied isolated event-counter layouts',root)

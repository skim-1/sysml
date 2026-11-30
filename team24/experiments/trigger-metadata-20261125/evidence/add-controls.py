"""Isolated immutable-trigger metadata experiments, applied to frozen study33 source."""
from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 t=p.with_name(p.name+'.metadata-tmp');t.write_text(s);os.replace(t,p)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _single_producer_store():','''def _trigger_metadata_mode():
    raw=os.environ.get("MPK_TRIGGER_METADATA_MODE","0")
    if raw not in ("0","1","2","3","4"):
        raise ValueError("Invalid trigger_metadata_mode")
    mode=int(raw)
    if mode:
        if os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo" or _identity_control()!="zero_split":
            raise ValueError("trigger_metadata_mode requires zero-lending FIFO")
        if not _local_reduce_ready_enabled() or _fast_empty_signals():
            raise ValueError("trigger_metadata_mode requires local guard and original empty path")
        if _single_producer_store()!=(mode==3):
            raise ValueError("trigger_metadata_mode and single_producer_store mismatch")
    return mode


def _single_producer_store():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        "-DMPK_TRIGGER_METADATA_MODE="+str(_trigger_metadata_mode()),''')
s=one(s,'            "single_producer_store": _single_producer_store(),','''            "single_producer_store": _single_producer_store(),
            "trigger_metadata_mode": _trigger_metadata_mode(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("trigger_metadata_mode",0)!=_trigger_metadata_mode():
            errors.append("trigger_metadata_mode: compiled metadata implementation mismatch")
''')
s=one(s,'  int single_store=0;unsigned long long proven_events=0;','''  int metadata_mode=MPK_TRIGGER_METADATA_MODE;
  unsigned long long metadata_proof=0;
#if MPK_TRIGGER_METADATA_MODE==2 || MPK_TRIGGER_METADATA_MODE==3
  metadata_proof=host_single_producer_store_count;
#endif
  PyObject *metadata=Py_BuildValue("(iK)",metadata_mode,metadata_proof);
  PyDict_SetItemString(result,"compiled_trigger_metadata_mode",metadata);Py_DECREF(metadata);
  int single_store=0;unsigned long long proven_events=0;''');save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'#ifdef MPK_SINGLE_PRODUCER_STORE\n#include "single_store_proof.h"','''#ifndef MPK_TRIGGER_METADATA_MODE
#define MPK_TRIGGER_METADATA_MODE 0
#endif
#if MPK_TRIGGER_METADATA_MODE<0 || MPK_TRIGGER_METADATA_MODE>4
#error "Invalid trigger metadata mode"
#endif
#if MPK_TRIGGER_METADATA_MODE==3 && !defined(MPK_SINGLE_PRODUCER_STORE)
#error "Cached-store mode needs the single-producer proof"
#endif
#if MPK_TRIGGER_METADATA_MODE!=0 && MPK_TRIGGER_METADATA_MODE!=3 && defined(MPK_SINGLE_PRODUCER_STORE)
#error "Only cached-store metadata mode may replace the atomic"
#endif
#if MPK_TRIGGER_METADATA_MODE!=0 && (!defined(MPK_IDENTITY_ZERO_SPLIT) && !defined(MPK_ALLOW_ZERO_LENDING))
#error "Metadata experiment requires zero-lending runtime"
#endif
#if defined(MPK_SINGLE_PRODUCER_STORE) || MPK_TRIGGER_METADATA_MODE==2
#include "single_store_proof.h"''')
# Same host proof protects the atomic EMPTY fast path's event-type assumption.
s=one(s,'#ifdef MPK_SINGLE_PRODUCER_STORE\n  if(npes<2', '#if defined(MPK_SINGLE_PRODUCER_STORE) || MPK_TRIGGER_METADATA_MODE==2\n  if(npes<2')
old='''#ifdef MPK_SINGLE_PRODUCER_STORE
        if(event_index!=1 && event_index!=static_cast<size_t>(config.num_events-1) &&
           config.all_event_num_triggers[event_index]==1) {
          // The host proof orders the sole producer before local pass end.
          st_release_gpu_u64(&config.all_event_counters[event_index],
                            get_task_iteration_num(task_ids[queue_pos]));
        } else {
#endif
        EventCounter count = atom_add_release_gpu_u64(
            &config.all_event_counters[event_index], 1);
        int num_triggers = config.all_event_num_triggers[event_index];'''
new='''#if MPK_TRIGGER_METADATA_MODE!=0
        // Immutable from host initialization through this kernel invocation.
#if MPK_TRIGGER_METADATA_MODE==4
        const int num_triggers=__ldg(&config.all_event_num_triggers[event_index]);
#else
        const int num_triggers=config.all_event_num_triggers[event_index];
#endif
#endif
#if MPK_TRIGGER_METADATA_MODE==2 || MPK_TRIGGER_METADATA_MODE==3
        if(event_index>1 && event_index<static_cast<size_t>(config.num_events-1) && num_triggers==1) {
#if MPK_TRIGGER_METADATA_MODE==2
          // Same predicate/bookkeeping as mode3, retaining atomic addition.
          atom_add_release_gpu_u64(&config.all_event_counters[event_index],1);
#else
          st_release_gpu_u64(&config.all_event_counters[event_index],
                            get_task_iteration_num(task_ids[queue_pos]));
#endif
        } else {
#elif defined(MPK_SINGLE_PRODUCER_STORE)
        // Mode zero reproduces the previously tested store implementation.
        if(event_index!=1 && event_index!=static_cast<size_t>(config.num_events-1) &&
           config.all_event_num_triggers[event_index]==1) {
          st_release_gpu_u64(&config.all_event_counters[event_index],
                            get_task_iteration_num(task_ids[queue_pos]));
        } else {
#endif
        EventCounter count = atom_add_release_gpu_u64(
            &config.all_event_counters[event_index], 1);
#if MPK_TRIGGER_METADATA_MODE==0
        int num_triggers = config.all_event_num_triggers[event_index];
#endif'''
s=one(s,old,new)
s=one(s,'#ifdef MPK_SINGLE_PRODUCER_STORE\n        }\n#endif\n#ifdef MPK_FAST_EMPTY_SIGNALS', '#if defined(MPK_SINGLE_PRODUCER_STORE) || MPK_TRIGGER_METADATA_MODE==2\n        }\n#endif\n#ifdef MPK_FAST_EMPTY_SIGNALS')
save(p,s);print('Applied trigger metadata modes:',root)

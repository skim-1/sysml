from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 t=p.with_name(p.name+'.packed-tmp');t.write_text(s);os.replace(t,p)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _trigger_metadata_mode():','''def _packed_task_counts_mask():
    raw=os.environ.get("MPK_PACKED_TASK_COUNTS_MASK","0")
    if raw not in ("0","1","2","3"):raise ValueError("Invalid packed_task_counts_mask")
    mode=int(raw)
    if mode:
        if _identity_control()!="zero_split" or os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":
            raise ValueError("packed_task_counts_mask requires zero-lending FIFO")
        if not _local_reduce_ready_enabled() or _trigger_metadata_mode() or _single_producer_store() or _fast_empty_signals() or _gpu_local_poll():
            raise ValueError("packed_task_counts_mask cannot mix with other counter experiments")
    return mode


def _trigger_metadata_mode():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        "-DMPK_PACKED_TASK_COUNTS_MASK="+str(_packed_task_counts_mask()),''')
s=one(s,'            "trigger_metadata_mode": _trigger_metadata_mode(),','''            "trigger_metadata_mode": _trigger_metadata_mode(),
            "packed_task_counts_mask": _packed_task_counts_mask(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("packed_task_counts_mask",0)!=_packed_task_counts_mask():
            errors.append("packed_task_counts_mask: compiled descriptor encoding mismatch")
''')
s=one(s,'  int metadata_mode=MPK_TRIGGER_METADATA_MODE;','''  PyObject *packed_proof=Py_BuildValue("(iiiii)",MPK_PACKED_TASK_COUNTS_MASK,
      static_cast<int>(sizeof(TaskDesc)),static_cast<int>(offsetof(TaskDesc,trigger_event)),
      static_cast<int>(host_packed_count_max),static_cast<int>(host_packed_variant_max));
  PyDict_SetItemString(result,"compiled_packed_task_counts",packed_proof);Py_DECREF(packed_proof);
  int metadata_mode=MPK_TRIGGER_METADATA_MODE;''');save(p,s)
p=root/'include/mirage/persistent_kernel/runtime_header.h';s=p.read_text()
s=one(s,'struct alignas(16) TaskDesc {','''#ifndef MPK_PACKED_TASK_COUNTS_MASK
#define MPK_PACKED_TASK_COUNTS_MASK 0
#endif
#if MPK_PACKED_TASK_COUNTS_MASK<0 || MPK_PACKED_TASK_COUNTS_MASK>3
#error "Invalid packed task counts mask"
#endif
struct alignas(16) TaskDesc {''')
s=one(s,'  TaskDesc(FullTaskDesc t)\n','  TaskDesc(FullTaskDesc t)\n')
s=one(s,'    for (int i = 0; i < t.num_inputs; i++) {\n      input_ptrs[i]', '''#if MPK_PACKED_TASK_COUNTS_MASK!=0
    cached_trigger_count=0;cached_dependency_count=0;
#endif
    for (int i = 0; i < t.num_inputs; i++) {
      input_ptrs[i]''')
s=one(s,'  TaskType task_type;\n  unsigned variant_id;\n  EventId trigger_event;', '''  TaskType task_type;
#if MPK_PACKED_TASK_COUNTS_MASK!=0
  unsigned variant_id:16;
  unsigned cached_trigger_count:8;
  unsigned cached_dependency_count:8;
#else
  unsigned variant_id;
#endif
  EventId trigger_event;''')
s=one(s,'struct RuntimeConfig {','''#if MPK_PACKED_TASK_COUNTS_MASK!=0
static_assert(sizeof(TaskDesc)==128,"Packed TaskDesc size changed");
static_assert(alignof(TaskDesc)==16,"Packed TaskDesc alignment changed");
static_assert(offsetof(TaskDesc,trigger_event)==8,"Packed count word shifted event");
static_assert(offsetof(TaskDesc,dependent_event)==16,"Packed count word shifted dependency");
static_assert(offsetof(TaskDesc,input_ptrs)==24,"Packed count word shifted inputs");
#endif
struct RuntimeConfig {''');save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'#include "queue_ring_index.h"','''#include "queue_ring_index.h"
static unsigned host_packed_count_max=0,host_packed_variant_max=0;''')
s=one(s,'''        EventCounter needed_counts =
            static_cast<EventCounter>(
                config.all_event_num_triggers[event_index]) *
            get_task_iteration_num(task_ids[queue_pos]);''','''        EventCounter needed_counts =
            static_cast<EventCounter>(
#if (MPK_PACKED_TASK_COUNTS_MASK&1)!=0
                task_desc->cached_dependency_count) *
#else
                config.all_event_num_triggers[event_index]) *
#endif
            get_task_iteration_num(task_ids[queue_pos]);''')
s=one(s,'''        int num_triggers = config.all_event_num_triggers[event_index];''','''#if (MPK_PACKED_TASK_COUNTS_MASK&2)!=0
        int num_triggers = task_desc->cached_trigger_count;
#else
        int num_triggers = config.all_event_num_triggers[event_index];
#endif''')
s=one(s,'''  std::vector<TaskDesc> all_tasks;
  for (auto const &ft : all_fulltasks) {
    TaskDesc task_desc(ft);''','''  std::vector<TaskDesc> all_tasks;
#if MPK_PACKED_TASK_COUNTS_MASK!=0
  host_packed_count_max=0;host_packed_variant_max=0;
  for(auto const &ev:all_events) {
    if(ev.num_triggers<0 || ev.num_triggers>255)
      throw std::invalid_argument("Event count does not fit packed descriptor");
    host_packed_count_max=std::max(host_packed_count_max,static_cast<unsigned>(ev.num_triggers));
  }
#endif
  for (auto const &ft : all_fulltasks) {
#if MPK_PACKED_TASK_COUNTS_MASK!=0
    if(ft.variant_id>65535)
      throw std::invalid_argument("Task variant does not fit packed descriptor");
    host_packed_variant_max=std::max(host_packed_variant_max,ft.variant_id);
#endif
    TaskDesc task_desc(ft);
#if MPK_PACKED_TASK_COUNTS_MASK!=0
    auto packed_count=[&](EventId id)->unsigned {
      if(id==EVENT_INVALID_ID)return 0;
      if(((id>>32)&0xffffu)!=static_cast<unsigned>(global_runtime_config.my_gpu_id)) {
        if((id&EVENT_NVSHMEM_TAG)!=0)return 0; // remote-trigger count is never used locally
        throw std::invalid_argument("Packed descriptor has foreign ordinary event");
      }
      size_t i=id&0xffffffffu;
      if(i>=all_events.size())throw std::invalid_argument("Packed descriptor event index out of range");
      return static_cast<unsigned>(all_events[i].num_triggers);
    };
    task_desc.cached_trigger_count=packed_count(ft.trigger_event);
    task_desc.cached_dependency_count=packed_count(ft.dependent_event);
    if(task_desc.variant_id!=ft.variant_id ||
       task_desc.cached_trigger_count!=packed_count(ft.trigger_event) ||
       task_desc.cached_dependency_count!=packed_count(ft.dependent_event))
      throw std::invalid_argument("Packed descriptor roundtrip mismatch");
#endif''')
save(p,s);print('Applied packed immutable task counts',root)

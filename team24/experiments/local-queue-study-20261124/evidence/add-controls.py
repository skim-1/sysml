"""Guarded offline specializations: one populated worker queue; unused epochs."""
from pathlib import Path
import os,sys
root=Path(sys.argv[1]);changes={}
def one(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _queue_prefetch_cap():','''def _single_local_queue():
    value=os.environ.get("MPK_SINGLE_LOCAL_QUEUE","0")
    if value not in ("0","1"):raise ValueError("Invalid MPK_SINGLE_LOCAL_QUEUE")
    if value=="1":
        if os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":raise ValueError("Single queue requires FIFO")
        if os.environ.get("MPK_RUNTIME_POLICY","fifo")!="fifo" and _identity_control()!="zero_split":
            raise ValueError("Single queue experiment requires FIFO or zero_split")
    return int(value)


def _skip_unused_epoch_work():
    value=os.environ.get("MPK_SKIP_UNUSED_EPOCH_WORK","0")
    if value not in ("0","1"):raise ValueError("Invalid MPK_SKIP_UNUSED_EPOCH_WORK")
    if value=="1" and _identity_control()!="zero_split":raise ValueError("Epoch-work control requires zero lenders")
    return int(value)


def _runtime_config_cold_tail():
    value=os.environ.get("MPK_RUNTIME_CONFIG_COLD_TAIL","0")
    if value not in ("0","1"):raise ValueError("Invalid MPK_RUNTIME_CONFIG_COLD_TAIL")
    if value=="1" and _identity_control()!="zero_split":raise ValueError("Config layout control requires zero_split")
    return int(value)


def _queue_prefetch_cap():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *(["-DMPK_SINGLE_LOCAL_QUEUE"] if _single_local_queue() else []),
        *(["-DMPK_SKIP_UNUSED_EPOCH_WORK"] if _skip_unused_epoch_work() else []),''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *(["-DMPK_RUNTIME_CONFIG_COLD_TAIL"] if _runtime_config_cold_tail() else []),''')
s=one(s,'            "queue_prefetch_cap": _queue_prefetch_cap(),','''            "queue_prefetch_cap": _queue_prefetch_cap(),
            "single_local_queue": _single_local_queue(),
            "skip_unused_epoch_work": _skip_unused_epoch_work(),''')
s=one(s,'            "queue_prefetch_cap": _queue_prefetch_cap(),','''            "queue_prefetch_cap": _queue_prefetch_cap(),
            "runtime_config_cold_tail": _runtime_config_cold_tail(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("single_local_queue",0)!=_single_local_queue():
            errors.append("single_local_queue: compiled queue-count mismatch")
        if saved.get("skip_unused_epoch_work",0)!=_skip_unused_epoch_work():
            errors.append("skip_unused_epoch_work: compiled epoch-work mismatch")
''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("runtime_config_cold_tail",0)!=_runtime_config_cold_tail():
            errors.append("runtime_config_cold_tail: compiled layout mismatch")
''')
s=one(s,'  PyObject *result = PyDict_New();\n','''  PyObject *result = PyDict_New();
  int single_queue = 0, skip_epoch = 0, cold_tail = 0;
#ifdef MPK_SINGLE_LOCAL_QUEUE
  single_queue = 1;
#endif
#ifdef MPK_SKIP_UNUSED_EPOCH_WORK
  skip_epoch = 1;
#endif
#ifdef MPK_RUNTIME_CONFIG_COLD_TAIL
  cold_tail = 1;
#endif
  PyObject *features = Py_BuildValue("(iii)", single_queue, skip_epoch, cold_tail);
  PyDict_SetItemString(result, "compiled_queue_epoch_layout_flags", features);
  Py_DECREF(features);
  PyObject *layout = Py_BuildValue("(KKKK)",
      static_cast<unsigned long long>(sizeof(RuntimeConfig)),
      static_cast<unsigned long long>(offsetof(RuntimeConfig, all_tasks)),
      static_cast<unsigned long long>(offsetof(RuntimeConfig, all_events)),
      static_cast<unsigned long long>(offsetof(RuntimeConfig, worker_queues)));
  PyDict_SetItemString(result, "runtime_config_size_tasks_events_queues_offsets", layout);
  Py_DECREF(layout);
''');changes[p]=s
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'''#ifdef MPK_DYNAMIC_ROLES
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < config.dynamic_epochs * config.num_workers;''','''#ifdef MPK_DYNAMIC_ROLES
#ifndef MPK_SKIP_UNUSED_EPOCH_WORK
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < config.dynamic_epochs * config.num_workers;''')
s=one(s,'''    config.dynamic_chunk_ends[i]=0;
#endif
  for (int i = blockIdx.x * blockDim.x + threadIdx.x;''','''    config.dynamic_chunk_ends[i]=0;
#endif
#endif // retain cursor/stat initialization, skip only unused epoch work
  for (int i = blockIdx.x * blockDim.x + threadIdx.x;''')
s=one(s,'''  int num_worker_queues = 1;
  if (config.num_gpus > 1) {''','''  int num_worker_queues = 1;
#ifndef MPK_SINGLE_LOCAL_QUEUE
  if (config.num_gpus > 1) {''')
s=one(s,'''    num_worker_queues++;
  }

  if (threadIdx.x == 0) {''','''    num_worker_queues++;
  }
#endif

  if (threadIdx.x == 0) {''')
s=one(s,'''#ifdef MPK_DYNAMIC_ROLES
      if (e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {''','''#if defined(MPK_DYNAMIC_ROLES) && !defined(MPK_SKIP_UNUSED_EPOCH_WORK)
      if (e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {''')
s=one(s,'''  _init_persistent_kernel(
      all_fulltasks, all_events, first_tasks, npes, mype, global_model_tensors);''','''  _init_persistent_kernel(
      all_fulltasks, all_events, first_tasks, npes, mype, global_model_tensors);
#ifdef MPK_SINGLE_LOCAL_QUEUE
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM) || MPK_QUEUE_POLICY!=0
#error "Single-queue experiment supports multi-GPU offline FIFO only"
#endif
  if (npes<2 || total_num_requests!=1 || num_remote_schedulers!=0)
    throw std::invalid_argument("Single-queue experiment requires only local schedulers and one offline request");
  for (auto const &event:all_events) {
    if (event.event_type!=EVENT_EMPTY && event.event_type!=EVENT_LAUNCH_DEPENDENT_TASKS &&
        event.event_type!=EVENT_END_OF_TASK_GRAPH && event.event_type!=EVENT_TERMINATION)
      throw std::invalid_argument("Unsupported single-queue experiment event type");
  }
#endif
#if defined(MPK_SKIP_UNUSED_EPOCH_WORK) && (!defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0)
#error "Epoch-work ablation requires the zero-lending identity control"
#endif''')
changes[p]=s
p=root/'include/mirage/persistent_kernel/runtime_header.h';s=p.read_text()
block='''  unsigned long long *dynamic_epoch_ends;
  unsigned long long *dynamic_worker_read_pos;
  unsigned long long *dynamic_role_stats;
  unsigned dynamic_epochs;
#ifdef MPK_LEND_CHUNK_ROWS
  unsigned long long *dynamic_chunk_ends;
  unsigned dynamic_chunks_per_epoch;
#endif'''
s=one(s,'#ifdef MPK_DYNAMIC_ROLES\n'+block,'#if defined(MPK_DYNAMIC_ROLES) && !defined(MPK_RUNTIME_CONFIG_COLD_TAIL)\n'+block)
s=one(s,'''  nvshmem_team_t *nvshmem_teams;
#endif
};''','''  nvshmem_team_t *nvshmem_teams;
#endif
#if defined(MPK_DYNAMIC_ROLES) && defined(MPK_RUNTIME_CONFIG_COLD_TAIL)
'''+block+'''
#endif
};''')
changes[p]=s
for p,s in changes.items():
    tmp=p.with_name(p.name+'.localqueue-tmp');tmp.write_text(s);os.replace(tmp,p)
print('Applied guarded one-queue and unused-epoch controls:',root)

"""Isolated experiment: single-writer FIFO tails, optionally published in batches.
Never apply to an executing source tree. Default 0 retains original atomics.
"""
from pathlib import Path
import os,sys
r=Path(sys.argv[1]);changes={}
def edit(rel,fn):
 p=r/rel;changes[p]=fn(p.read_text())
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
helper='''// Worker queue partitions have one scheduler writer. A release store
// publishes initialized descriptors; graph-control tasks must publish at once.
__device__ __forceinline__ void publish_worker_tail(
    RuntimeConfig const &config, size_t worker, size_t end, bool force) {
#ifdef MPK_QUEUE_PUBLISH_BATCH
  if (force || end % MPK_QUEUE_PUBLISH_BATCH == 0)
    st_release_gpu_u64(&config.worker_queue_last_ready_task_id[worker], end);
#else
  atom_add_release_gpu_u64(&config.worker_queue_last_ready_task_id[worker], 1);
#endif
}
'''
def header(s):
 s=one(s,'__device__ __forceinline__ void execute_scheduler(RuntimeConfig config,',helper+'\n__device__ __forceinline__ void execute_scheduler(RuntimeConfig config,')
 s=one(s,'''            atom_add_release_gpu_u64(&config.worker_queue_last_ready_task_id[i],
                                     1);''','''            publish_worker_tail(config, i, last_task_id + 1, true);''')
 a='''          atom_add_release_gpu_u64(
              &config.worker_queue_last_ready_task_id[next_worker], 1);'''
 assert s.count(a)==2
 s=s.replace(a,'''          publish_worker_tail(config, next_worker, last_task_id + 1, true);''',1) # BEGIN
 s=s.replace(a,'''          publish_worker_tail(config, next_worker, last_task_id + 1, false);''',1)
 s=one(s,'''              atom_add_release_gpu_u64(
                  &config.worker_queue_last_ready_task_id[next_worker], 1);''','''              publish_worker_tail(config, next_worker, last_task_id + 1, false);''')
 s=one(s,'''#ifdef MPK_DYNAMIC_ROLES
      if (e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {''','''#if defined(MPK_QUEUE_PUBLISH_BATCH) && MPK_QUEUE_PUBLISH_BATCH > 1
      // Flush the partial batch before finishing this launch event.
      for (size_t worker = my_first_worker; worker < my_last_worker; ++worker)
        publish_worker_tail(config, worker,
            worker_queue_next_free_task_pos[worker-my_first_worker], true);
#endif
#ifdef MPK_DYNAMIC_ROLES
      if (e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {''')
 s=one(s,'  global_runtime_config.split_worker_scheduler = (npes == 1);','''  global_runtime_config.split_worker_scheduler = (npes == 1);
#ifdef MPK_QUEUE_PUBLISH_BATCH
#if MPK_QUEUE_POLICY != 0
#error "Single-writer publication experiment requires FIFO worker queues"
#endif
  if (npes < 2 || num_remote_schedulers != 0)
    throw std::invalid_argument("queue publication experiment requires multi-GPU local schedulers");
#endif''')
 return s
edit('include/mirage/persistent_kernel/persistent_kernel.cuh',header)
def roles(s):
 s=one(s,'          atom_add_release_gpu_u64(&config.worker_queue_last_ready_task_id[worker], 1);','          publish_worker_tail(config, worker, pos + 1, true);')
 s=one(s,'            atom_add_release_gpu_u64(&config.worker_queue_last_ready_task_id[next_worker], 1);','            publish_worker_tail(config, next_worker, pos + 1, false);')
 s=one(s,'        for (size_t worker = first; worker < last; ++worker)\n          st_release_gpu_u64','''#if defined(MPK_QUEUE_PUBLISH_BATCH) && MPK_QUEUE_PUBLISH_BATCH > 1
        for (size_t worker = first; worker < last; ++worker)
          publish_worker_tail(config, worker, queue_positions[worker-first], true);
#endif
        for (size_t worker = first; worker < last; ++worker)
          st_release_gpu_u64''')
 return s
edit('include/mirage/persistent_kernel/dynamic_roles.cuh',roles)
edit('include/mirage/persistent_kernel/mpk_atoms.cuh',lambda s:one(s,'#ifdef MPK_DYNAMIC_ROLES\n__device__ __forceinline__ void st_release_gpu_u64','#if defined(MPK_DYNAMIC_ROLES) || defined(MPK_QUEUE_PUBLISH_BATCH)\n__device__ __forceinline__ void st_release_gpu_u64'))
def py(s):
 helper='''def _queue_publish_batch():
    value = os.environ.get("MPK_QUEUE_PUBLISH_BATCH", "0")
    if value not in ("0", "1", "4", "16"):
        raise ValueError("MPK_QUEUE_PUBLISH_BATCH must be 0, 1, 4 or 16")
    return int(value)


'''
 s=one(s,'def _local_reduce_ready_enabled():',helper+'def _local_reduce_ready_enabled():')
 s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *(["-DMPK_QUEUE_PUBLISH_BATCH=" + str(_queue_publish_batch())] if _queue_publish_batch() else []),''')
 s=one(s,'            "local_reduce_ready": _local_reduce_ready_enabled(),','''            "local_reduce_ready": _local_reduce_ready_enabled(),
            "queue_publish_batch": _queue_publish_batch(),''')
 s=one(s,'        errors = []\n','''        errors = []
        if saved.get("queue_publish_batch", 0) != _queue_publish_batch():
            errors.append("queue_publish_batch: compiled queue protocol mismatch")
''')
 return s
edit('python/mirage/mpk/persistent_kernel.py',py)
for p,s in changes.items():
 tmp=p.with_name(p.name+'.publish-tmp');tmp.write_text(s);os.replace(tmp,p)
print('Single-writer publication experiment installed:',r)

"""Diagnostic-only task identity ledger; apply to an existing snapshot clone.
Atomic file replacements preserve any hard-linked frozen source originals.
Adds no block barriers and makes no scheduling-policy change.
"""
from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def edit(rel,fn):
 p=root/rel;s=p.read_text();s=fn(s);tmp=p.with_name(p.name+'.ledger-tmp');tmp.write_text(s);os.replace(tmp,p)
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
edit('include/mirage/persistent_kernel/runtime_header.h',lambda s:one(s,'  int num_events;','  int num_events;\n  unsigned diag_tasks, diag_epochs;\n  unsigned *diag_task_counts, *diag_task_workers;'))
def header(s):
 s=one(s,'  // Send event to scheduler[0]','''  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < size_t(config.diag_tasks) * config.diag_epochs;
       i += blockDim.x * gridDim.x) {
    config.diag_task_counts[i] = 0;
    config.diag_task_workers[i] = 0;
  }
  // Send event to scheduler[0]''')
 s=one(s,'    TaskDesc *task_desc = task_descs + queue_pos;','''    TaskDesc *task_desc = task_descs + queue_pos;
    if (threadIdx.x == 0) {
      TaskId id = task_ids[queue_pos];
      size_t task = get_task_position_index(id), epoch = get_task_iteration_num(id);
      if (task >= config.diag_tasks || epoch >= config.diag_epochs) {
        printf("DIAG_BAD_ID rank=%d worker=%d epoch=%llu task=%llu\\n", config.my_gpu_id, worker_id, epoch, task);
        __trap();
      }
      auto observed = reinterpret_cast<unsigned const *>(task_desc);
      auto expected = reinterpret_cast<unsigned const *>(config.all_tasks + task);
      for (int word = 0; word < sizeof(TaskDesc)/sizeof(unsigned); ++word) {
        if (observed[word] != expected[word]) {
          printf("DIAG_BAD_DESCRIPTOR rank=%d worker=%d epoch=%llu task=%llu word=%d observed=%u expected=%u\\n", config.my_gpu_id, worker_id, epoch, task, word, observed[word], expected[word]);
          __trap();
        }
      }
    }''')
 s=one(s,'    // Trigger event\n    if (threadIdx.x == 0) {','''    // Identity ledger after task completion; no new CTA barrier.
    if (threadIdx.x == 0) {
      TaskId id = task_ids[queue_pos];
      size_t task = get_task_position_index(id), epoch = get_task_iteration_num(id);
      size_t slot = epoch * config.diag_tasks + task;
      unsigned old = atomicAdd(config.diag_task_counts + slot, 1u);
      config.diag_task_workers[slot] = worker_id + 1;
      if (old != 0) {
        printf("DIAG_DUPLICATE rank=%d worker=%d epoch=%llu task=%llu old=%u\\n", config.my_gpu_id, worker_id, epoch, task, old);
        __trap();
      }
    }
    // Trigger event
    if (threadIdx.x == 0) {''')
 s=one(s,'  global_runtime_config.num_events = (int)all_events.size();','''  global_runtime_config.diag_tasks = all_tasks.size();
  global_runtime_config.diag_epochs = static_cast<unsigned>(max_seq_length) + 1;
  size_t diag_bytes = size_t(global_runtime_config.diag_tasks) * global_runtime_config.diag_epochs * sizeof(unsigned);
  global_runtime_config.diag_task_counts = gpu_malloc<unsigned>(diag_bytes);
  global_runtime_config.diag_task_workers = gpu_malloc<unsigned>(diag_bytes);
  team24_debug_buffers["__task_counts"] = {global_runtime_config.diag_task_counts, diag_bytes};
  team24_debug_buffers["__task_workers"] = {global_runtime_config.diag_task_workers, diag_bytes};
  global_runtime_config.num_events = (int)all_events.size();''')
 s=one(s,'  gpu_free(global_runtime_config.all_tasks);','''  gpu_free(global_runtime_config.all_tasks);
  gpu_free(global_runtime_config.diag_task_counts);
  gpu_free(global_runtime_config.diag_task_workers);''')
 return s
edit('include/mirage/persistent_kernel/persistent_kernel.cuh',header)
edit('demo/qwen3/demo.py',lambda s:one(s,'"__event_counters", "__output_tokens", "__input_tokens"]','"__event_counters", "__output_tokens", "__input_tokens", "__task_counts", "__task_workers"]'))
print('Diagnostic task identity ledger installed:',root)

"""Output-stage fingerprints + reduction/source fingerprints in diagnostic clone.
Apply after host snapshots and task-identity ledger. Atomic replacements preserve
hard-linked originals. No new block barriers; no compute/scheduler policy change.
"""
from pathlib import Path
import os,sys
r=Path(sys.argv[1])
def edit(rel,fn):
 p=r/rel;tmp=p.with_name(p.name+'.stage-tmp');tmp.write_text(fn(p.read_text()));os.replace(tmp,p)
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
meta='''struct DiagStageMeta {
  int kind, base_slot, rows, cols, row_stride, remote_rank_stride, request_row;
};
'''
edit('include/mirage/persistent_kernel/runtime_header.h',lambda s:one(s,'struct RuntimeConfig {',meta+'''struct RuntimeConfig {
  DiagStageMeta *diag_stage_meta;
  unsigned long long *diag_stage_records;
  unsigned *diag_stage_active;
  unsigned diag_stage_slots;
'''))
helper='''// Two deterministic fingerprints over active BF16 matrix entries.
// Sequential thread-0 reads add no new CTA barrier; timing is diagnostic only.
__device__ __forceinline__ void diag_hash_stage(
    RuntimeConfig const &config, unsigned epoch, int slot,
    void const *pointer, int rows, int cols, int stride) {
  if (epoch >= 20) { printf("DIAG_STAGE_EPOCH_OVERFLOW %u\\n", epoch); __trap(); }
  auto values = reinterpret_cast<unsigned short const *>(pointer);
  unsigned long long a = 14695981039346656037ull;
  unsigned long long b = 0x9e3779b97f4a7c15ull;
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      unsigned long long v = values[size_t(row)*stride + col];
      a = (a ^ v) * 1099511628211ull;
      b ^= v + 0x9e3779b97f4a7c15ull + (b << 6) + (b >> 2);
    }
  }
  size_t at = (size_t(epoch) * config.diag_stage_slots + slot) * 2;
  config.diag_stage_records[at] = a;
  config.diag_stage_records[at+1] = b;
}
__device__ __forceinline__ void diag_stage_before(
    RuntimeConfig const &config, TaskDesc const *task, TaskId id) {
  if (threadIdx.x != 0) return;
  unsigned epoch = get_task_iteration_num(id);
  if (epoch >= 20) { printf("DIAG_STAGE_EPOCH_OVERFLOW %u\\n", epoch); __trap(); }
  int active = config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS];
  if (get_task_position_index(id) == 1) config.diag_stage_active[epoch] = active;
  DiagStageMeta m = config.diag_stage_meta[get_task_position_index(id)];
  int rows = min(m.rows, active);
  if (m.kind == 2) {
    diag_hash_stage(config, epoch, m.base_slot, task->input_ptrs[0], rows, m.cols, m.row_stride);
  } else if (m.kind == 3) {
    diag_hash_stage(config, epoch, m.base_slot+1, task->input_ptrs[0], rows, m.cols, m.row_stride);
    for (int rank = 0; rank < config.num_gpus; ++rank) {
      if (rank == config.my_gpu_id) continue;
      auto pointer = reinterpret_cast<unsigned short const *>(task->input_ptrs[1]) + size_t(rank)*m.remote_rank_stride;
      diag_hash_stage(config, epoch, m.base_slot+2+rank, pointer, rows, m.cols, m.row_stride);
    }
  }
}
__device__ __forceinline__ void diag_stage_after(
    RuntimeConfig const &config, TaskDesc const *task, TaskId id) {
  if (threadIdx.x != 0) return;
  DiagStageMeta m = config.diag_stage_meta[get_task_position_index(id)];
  if (m.kind != 1 && m.kind != 3) return;
  int active = config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS];
  if (task->task_type == TASK_RMS_NORM && m.request_row >= active) return;
  diag_hash_stage(config, get_task_iteration_num(id), m.base_slot,
                  task->output_ptrs[0], min(m.rows, active), m.cols, m.row_stride);
}
'''
def header(s):
 s=one(s,'  // Send event to scheduler[0]', '''  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < size_t(20)*config.diag_stage_slots*2; i += blockDim.x*gridDim.x)
    config.diag_stage_records[i] = 0;
  for (unsigned i = blockIdx.x*blockDim.x+threadIdx.x; i<20; i+=blockDim.x*gridDim.x)
    config.diag_stage_active[i] = 0;
  // Send event to scheduler[0]''')
 s=one(s,'#ifdef MPK_EXPLICIT_WORKER_STATE\nconstexpr int MPK_STATE_SLOTS',helper+'\n#ifdef MPK_EXPLICIT_WORKER_STATE\nconstexpr int MPK_STATE_SLOTS')
 s=one(s,'    // Successfully fetched a new task','    diag_stage_before(config, task_desc, task_ids[queue_pos]);\n    // Successfully fetched a new task')
 s=one(s,'    // Identity ledger after task completion; no new CTA barrier.','    diag_stage_after(config, task_desc, task_ids[queue_pos]);\n    // Identity ledger after task completion; no new CTA barrier.')
 alloc='''  std::vector<DiagStageMeta> stage_meta(all_fulltasks.size());
  unsigned stage_slots = 0;
  for (size_t task = 0; task < all_fulltasks.size(); ++task) {
    auto const &t = all_fulltasks[task];
    DiagStageMeta m = {0, -1, 0, 0, 0, 0, -1};
    if (t.task_type == TASK_NVSHMEM_ALLGATHER_STRIDED_PUT) {
      auto const &d = t.inputs[0];
      if (d.num_dims != 2 || d.data_type != 941 || d.stride[1] != 1)
        throw std::runtime_error("unexpected diagnostic send shape");
      m = {2, int(stage_slots++), d.dim[0], d.dim[1], d.stride[0], 0, -1};
    } else if (t.num_outputs > 0 && t.outputs[0].data_type == 941) {
      auto const &d = t.outputs[0];
      if (d.num_dims != 2 || d.stride[1] != 1)
        throw std::runtime_error("unexpected diagnostic output shape");
      m = {1, int(stage_slots++), d.dim[0], d.dim[1], d.stride[0], 0, -1};
      if (t.task_type == TASK_RMS_NORM) m.request_row = t.task_metadata.request_id;
      if (t.task_type == TASK_REDUCE) {
        auto const &remote = t.inputs[1];
        auto const &local = t.inputs[0];
        if (remote.num_dims != 3 || remote.dim[0] != 4 || remote.stride[1] != d.stride[0] ||
            remote.stride[2] != 1 || local.dim[0] != d.dim[0] || local.dim[1] != d.dim[1] ||
            local.stride[0] != d.stride[0])
          throw std::runtime_error("unexpected diagnostic reduction shape");
        m.kind = 3; m.remote_rank_stride = remote.stride[0]; stage_slots += 5;
      }
    }
    stage_meta[task] = m;
  }
  global_runtime_config.diag_stage_slots = stage_slots;
  global_runtime_config.diag_stage_meta = gpu_malloc<DiagStageMeta>(stage_meta.size()*sizeof(DiagStageMeta));
  cudaMemcpy(global_runtime_config.diag_stage_meta, stage_meta.data(), stage_meta.size()*sizeof(DiagStageMeta), cudaMemcpyHostToDevice);
  size_t stage_bytes = size_t(20)*stage_slots*2*sizeof(unsigned long long);
  global_runtime_config.diag_stage_records = gpu_malloc<unsigned long long>(stage_bytes);
  global_runtime_config.diag_stage_active = gpu_malloc<unsigned>(20*sizeof(unsigned));
  team24_debug_buffers["__stage_meta"] = {global_runtime_config.diag_stage_meta, stage_meta.size()*sizeof(DiagStageMeta)};
  team24_debug_buffers["__stage_records"] = {global_runtime_config.diag_stage_records, stage_bytes};
  team24_debug_buffers["__stage_active"] = {global_runtime_config.diag_stage_active, 20*sizeof(unsigned)};
  global_runtime_config.num_events = (int)all_events.size();'''
 s=one(s,'  global_runtime_config.num_events = (int)all_events.size();',alloc)
 s=one(s,'  gpu_free(global_runtime_config.diag_task_workers);','''  gpu_free(global_runtime_config.diag_task_workers);
  gpu_free(global_runtime_config.diag_stage_meta);
  gpu_free(global_runtime_config.diag_stage_records);
  gpu_free(global_runtime_config.diag_stage_active);''')
 return s
edit('include/mirage/persistent_kernel/persistent_kernel.cuh',header)
edit('demo/qwen3/demo.py',lambda s:one(s,'"__task_counts", "__task_workers"]','"__task_counts", "__task_workers", "__stage_records", "__stage_meta", "__stage_active"]'))
print('Stage fingerprints installed',r)

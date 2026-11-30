"""PREPARED diagnostic A/B patch; apply ONLY to an isolated stage+ledger clone.

This script has not been applied to the working runtime. Both A/B builds allocate
and snapshot the same immutable local-dependency map. Only TEAM24_LOCAL_READY=1
adds a local completion-counter wait before the existing dependency wait. No new
CTA barriers, compute tasks, tensor buffers or communication operations are added.
Atomic file replacement preserves hard-linked frozen source originals.
"""
from pathlib import Path
import os,sys

root=Path(sys.argv[1]).resolve()
def one(s,old,new):
    assert s.count(old)==1,(old,s.count(old))
    return s.replace(old,new,1)

def atomic_write(path,text):
    temp=path.with_name(path.name+'.local-ready-tmp')
    temp.write_text(text)
    os.replace(temp,path)

# Prepare every edit and validate every anchor before replacing any file.
paths={key:root/rel for key,rel in {
    'runtime':'include/mirage/persistent_kernel/runtime_header.h',
    'header':'include/mirage/persistent_kernel/persistent_kernel.cuh',
    'python':'python/mirage/mpk/persistent_kernel.py',
    'demo':'demo/qwen3/demo.py',
}.items()}
texts={key:path.read_text() for key,path in paths.items()}
assert 'diag_task_counts' in texts['runtime'] and 'diag_stage_meta' in texts['runtime'], 'Apply host snapshots, task ledger, and stage capture first'
assert 'diag_local_dependencies' not in texts['runtime'], 'Patch already installed'
texts['runtime']=one(texts['runtime'],'struct RuntimeConfig {','''struct RuntimeConfig {
  EventId *diag_local_dependencies;
''')

allocation='''  // Diagnostic-only map: identical allocations for guard-off and guard-on.
  // TensorDesc.base_ptr already includes the generated tensor slice offset.
  std::vector<EventId> local_dependencies(all_fulltasks.size(), EVENT_INVALID_ID);
  std::map<void *, size_t> latest_local_writer;
  size_t local_dependency_count = 0;
  for (size_t task = 0; task < all_fulltasks.size(); ++task) {
    auto const &current = all_fulltasks[task];
    if (current.task_type == TASK_REDUCE) {
      if (current.num_inputs < 2)
        throw std::runtime_error("local-ready reduction lacks local/remote inputs");
      auto const &input = current.inputs[0];
      auto found = latest_local_writer.find(input.base_ptr);
      if (found == latest_local_writer.end())
        throw std::runtime_error("local-ready reduction has no preceding local writer");
      auto const &producer = all_fulltasks[found->second];
      if (producer.num_outputs < 1 || producer.outputs[0].base_ptr != input.base_ptr)
        throw std::runtime_error("local-ready local writer output-0 pointer mismatch");
      auto const &output = producer.outputs[0];
      if (input.num_dims != 2 || output.num_dims != 2 ||
          input.data_type != 941 || output.data_type != 941 ||
          input.dim[0] != output.dim[0] || input.dim[1] != output.dim[1] ||
          input.stride[0] != output.stride[0] || input.stride[1] != output.stride[1] ||
          input.stride[1] != 1)
        throw std::runtime_error("local-ready local producer BF16 shape/stride mismatch");
      EventId event = producer.trigger_event;
      if (event == EVENT_INVALID_ID || (event & EVENT_NVSHMEM_TAG) != 0 ||
          ((event >> 32) & 0xffff) != static_cast<size_t>(mype) ||
          (event & 0xffffffff) >= all_events.size() ||
          all_events[event & 0xffffffff].num_triggers <= 0)
        throw std::runtime_error("local-ready producer event is not a valid own-GPU completion");
      local_dependencies[task] = event;
      ++local_dependency_count;
    }
    // Sends write a remote GPU's symmetric buffer, not a local producer tile.
    if (current.task_type != TASK_NVSHMEM_ALLGATHER_STRIDED_PUT) {
      for (int output = 0; output < current.num_outputs; ++output)
        if (current.outputs[output].base_ptr != nullptr)
          latest_local_writer[current.outputs[output].base_ptr] = task;
    }
  }
  size_t local_dependency_bytes = local_dependencies.size()*sizeof(EventId);
  global_runtime_config.diag_local_dependencies = gpu_malloc<EventId>(local_dependency_bytes);
  CUDA_CHECK(cudaMemcpy(global_runtime_config.diag_local_dependencies,
                        local_dependencies.data(), local_dependency_bytes,
                        cudaMemcpyHostToDevice));
  team24_debug_buffers["__local_dependencies"] = {
      global_runtime_config.diag_local_dependencies, local_dependency_bytes};
  fprintf(stderr, "[DIAG LOCAL READY] mapped %zu local reductions\\n", local_dependency_count);
  global_runtime_config.num_events = (int)all_events.size();'''
texts['header']=one(texts['header'],'  global_runtime_config.num_events = (int)all_events.size();',allocation)
wait='''    if (threadIdx.x == 0) {
#ifdef TEAM24_CHECK_LOCAL_READY
      // The remote event covers the other GPUs; also wait for our own input.
      EventId local_event = config.diag_local_dependencies[
          get_task_position_index(task_ids[queue_pos])];
      if (local_event != EVENT_INVALID_ID) {
        size_t local_index = get_event_position_index(local_event);
        EventCounter local_needed = static_cast<EventCounter>(
            config.all_event_num_triggers[local_index]) *
            get_task_iteration_num(task_ids[queue_pos]);
        while (ld_acquire_sys_u64(&config.all_event_counters[local_index]) < local_needed)
          __nanosleep(10);
      }
#endif
      if (task_desc->dependent_event != EVENT_INVALID_ID) {'''
texts['header']=one(texts['header'],'''    if (threadIdx.x == 0) {
      if (task_desc->dependent_event != EVENT_INVALID_ID) {''',wait)
texts['header']=one(texts['header'],'  gpu_free(global_runtime_config.diag_stage_active);','''  gpu_free(global_runtime_config.diag_stage_active);
  gpu_free(global_runtime_config.diag_local_dependencies);''')

texts['python']=one(texts['python'],'''    runtime_policy = os.environ.get("MPK_RUNTIME_POLICY", "fifo")
    runtime_defines =''','''    local_ready_setting = os.environ.get("TEAM24_LOCAL_READY", "0")
    if local_ready_setting not in ("0", "1"):
        raise ValueError("TEAM24_LOCAL_READY must be 0 or 1")
    local_ready_defines = ["-DTEAM24_CHECK_LOCAL_READY"] if local_ready_setting == "1" else []
    runtime_policy = os.environ.get("MPK_RUNTIME_POLICY", "fifo")
    runtime_defines =''')
texts['python']=one(texts['python'],'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *local_ready_defines,''')
texts['python']=one(texts['python'],'''            "queue_policy": os.environ.get("MPK_QUEUE_POLICY", "fifo"),''','''            "queue_policy": os.environ.get("MPK_QUEUE_POLICY", "fifo"),
            "local_ready_guard": os.environ.get("TEAM24_LOCAL_READY", "0") == "1",''')
texts['python']=one(texts['python'],'''        errors = []
        # Metadata predating''','''        errors = []
        if bool(saved.get("local_ready_guard", False)) != (os.environ.get("TEAM24_LOCAL_READY", "0") == "1"):
            errors.append("local_ready_guard: compiled kernel readiness check mismatch")
        # Metadata predating''')
texts['demo']=one(texts['demo'],'"__stage_active"]','"__stage_active", "__local_dependencies"]')

for key,path in paths.items():
    atomic_write(path,texts[key])
print('Diagnostic local-ready A/B support installed:',root)
print('Guard disabled by default; compile with TEAM24_LOCAL_READY=1 to enable.')

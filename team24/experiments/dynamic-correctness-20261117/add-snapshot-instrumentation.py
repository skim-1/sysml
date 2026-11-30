"""Add host-only tensor snapshots to an isolated diagnostic source copy.
Does not change task descriptors, GPU compute, queue code, or graph shape.
"""
from pathlib import Path
import sys
r=Path(sys.argv[1]);p=r/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text();a='static std::map<std::string, void *> global_model_tensors;';assert s.count(a)==1;s=s.replace(a,a+'\nstatic std::map<std::string, std::pair<void *, size_t>> team24_debug_buffers;');p.write_text(s)
p=r/'python/mirage/mpk/persistent_kernel.py';s=p.read_text();a='''        cuda_code_path = os.path.join(tempdir, "test.cu")''';b='''        # Host-only registration for a frozen correctness diagnostic.
        import re
        src = results["cuda_code"]
        allocs = dict(re.findall(r"cudaMalloc\\(&([A-Za-z_][A-Za-z_0-9]*),\\s*(\\d+)\\)", src))
        allocs.update(dict(re.findall(r"void \\*([A-Za-z_][A-Za-z_0-9]*) = nvshmem_malloc\\((\\d+)\\)", src)))
        names = ["argmax_in", "argmax_part_value", "argmax_part_index", "rmsnorm_out", "mlp_final", "attn_allreduce_out"]
        if not all(name in allocs for name in names):
            raise ValueError("diagnostic buffer allocation size unavailable")
        names += [name for name in ["attn_proj_out", "mlp_out", "all_reduce_buf", "all_reduce_buf_alt"] if name in allocs]
        registration = "\\n".join('  team24_debug_buffers["'+name+'"] = {all_tensors.at("'+name+'"), '+allocs[name]+'};' for name in names) + "\\n"
        anchor = "  construct_task_graph(num_gpus, my_gpu_id, all_tasks, all_events, first_tasks, all_tensors);"
        if src.count(anchor) != 1: raise ValueError("diagnostic graph registration anchor missing")
        results["cuda_code"] = src.replace(anchor, registration+anchor)
        cuda_code_path = os.path.join(tempdir, "test.cu")''';assert s.count(a)==1;s=s.replace(a,b,1)
a='''static PyMethodDef ModuleMethods[] = {''';b='''static PyObject *snapshot_tensor_func(PyObject *self, PyObject *args) {
  char const *name;
  if (!PyArg_ParseTuple(args, "s", &name)) return NULL;
  void *pointer = nullptr; size_t bytes = 0;
  if (std::string(name) == "__event_counters") {
    pointer = global_runtime_config.all_event_counters;
    bytes = global_runtime_config.num_events * sizeof(unsigned long long);
  } else if (std::string(name) == "__output_tokens") {
    pointer = global_runtime_config.output_tokens;
    bytes = MPK_MAX_NUM_BATCHED_TOKENS * sizeof(long long);
  } else if (std::string(name) == "__input_tokens") {
    pointer = global_runtime_config.input_tokens;
    bytes = MPK_MAX_NUM_BATCHED_TOKENS * sizeof(long long);
  } else {
    auto it = team24_debug_buffers.find(name);
    if (it == team24_debug_buffers.end()) { PyErr_SetString(PyExc_KeyError, name); return NULL; }
    pointer = it->second.first; bytes = it->second.second;
  }
  PyObject *data = PyBytes_FromStringAndSize(NULL, bytes);
  if (!data) return NULL;
  cudaError_t error = cudaMemcpy(PyBytes_AS_STRING(data), pointer, bytes, cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) { Py_DECREF(data); PyErr_SetString(PyExc_RuntimeError, cudaGetErrorString(error)); return NULL; }
  return data;
}
static PyMethodDef ModuleMethods[] = {
  {"snapshot_tensor_func", snapshot_tensor_func, METH_VARARGS, "copy named diagnostic buffers after timing"},''';assert s.count(a)==1;s=s.replace(a,b,1)
a='''        self.experimental_stats_func = getattr(mod, "experimental_stats_func", lambda: {})''';assert s.count(a)==2;s=s.replace(a,a+'\n        self.snapshot_tensor_func = getattr(mod, "snapshot_tensor_func", None)');p.write_text(s)
p=r/'demo/qwen3/demo.py';s=p.read_text();a='''    parser.add_argument("--diagnose-output",''';b='''    parser.add_argument("--snapshot-dir", type=str, default=None)
    parser.add_argument("--diagnose-output",''';assert s.count(a)==1;s=s.replace(a,b,1)
a='''                with open(f"rank{rank}.trials.json", "w") as metric_file:''';b='''                if args.snapshot_dir:
                    from pathlib import Path
                    if world_size > 1: comm.Barrier()
                    if mpk.snapshot_tensor_func is None: raise RuntimeError("snapshot extension missing")
                    target = Path(args.snapshot_dir); target.mkdir(parents=True, exist_ok=True)
                    snapshots = {}
                    snapshot_names = ["argmax_in", "argmax_part_value", "argmax_part_index", "rmsnorm_out", "mlp_final", "attn_allreduce_out", "attn_proj_out", "mlp_out", "all_reduce_buf", "__event_counters", "__output_tokens", "__input_tokens"]
                    if args.communication_buffers == 2: snapshot_names.append("all_reduce_buf_alt")
                    for name in snapshot_names:
                        data = mpk.snapshot_tensor_func(name)
                        path = target / f"rank{rank}-trial{trial:02d}-{name}.bin"
                        path.write_bytes(data); snapshots[name] = str(path)
                    benchmark_trials[-1]["snapshots"] = snapshots
                with open(f"rank{rank}.trials.json", "w") as metric_file:''';assert s.count(a)==1;s=s.replace(a,b,1);p.write_text(s)
print('Host-only snapshots installed in',r)

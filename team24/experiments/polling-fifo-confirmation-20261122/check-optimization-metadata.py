"""CPU-only regression for actual opt-in helpers and compiled-cache rejection."""
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

root = Path(sys.argv[1])
source = root / 'python/mirage/mpk/persistent_kernel.py'
tree = ast.parse(source.read_text())
names = ['_gpu_local_poll', '_fast_empty_signals', '_skip_ready_sleep',
         '_stable_root_assignment', '_queue_publish_batch',
         '_local_reduce_ready_enabled']
functions = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
assert len(functions) == len(names)
validator = next(node for cls in tree.body if isinstance(cls, ast.ClassDef)
                 for node in cls.body if isinstance(node, ast.FunctionDef)
                 and node.name == '_validate_kernel_compatibility')
namespace = {'json': json, 'os': os}
exec(compile(ast.Module(body=functions + [validator], type_ignores=[]),
             str(source), 'exec'), namespace)
settings = {
    'MPK_GPU_LOCAL_POLL': ('_gpu_local_poll', 'gpu_local_poll', True),
    'MPK_FAST_EMPTY_SIGNALS': ('_fast_empty_signals', 'fast_empty_signals', True),
    'MPK_SKIP_READY_SLEEP': ('_skip_ready_sleep', 'skip_ready_sleep', True),
    'MPK_STABLE_ROOT_ASSIGNMENT': ('_stable_root_assignment', 'stable_root_assignment', True),
    'MPK_QUEUE_PUBLISH_BATCH': ('_queue_publish_batch', 'queue_publish_batch', 1),
}
fields = dict(mode='offline', max_seq_length=118, max_num_batched_requests=1,
              max_num_batched_tokens=8, max_tokens_per_request=8,
              max_num_pages=2, page_size=4096, world_size=4, rank=0, cuda_cc=80)
obj = types.SimpleNamespace(
    **{key: value for key, value in fields.items() if key not in ('rank', 'cuda_cc')},
    mpi_rank=0, target_cc=80, _model_tensors={})
checks = 0
with patch.dict(os.environ, {}, clear=True), tempfile.TemporaryDirectory() as folder:
    metadata = Path(folder) / 'metadata.json'
    base = dict(fields, queue_policy='fifo', runtime_policy='fifo', lending_blocks=4,
                tensor_names=[], local_reduce_ready=False)
    for env, (helper, field, enabled) in settings.items():
        assert not namespace[helper]()
        for invalid in ('invalid', '-1', '2'):
            os.environ[env] = invalid
            try:
                namespace[helper]()
                raise AssertionError(f'{env} accepted {invalid}')
            except ValueError:
                checks += 1
        os.environ[env] = '1'
        assert namespace[helper]() == enabled
        for saved_value in (None, enabled):
            saved = dict(base)
            if saved_value is not None:
                saved[field] = saved_value
            metadata.write_text(json.dumps(saved))
            try:
                namespace['_validate_kernel_compatibility'](obj, str(metadata))
                assert saved_value == enabled, f'{field}: incompatible cache accepted'
            except ValueError as error:
                assert saved_value is None and field in str(error)
            checks += 1
        os.environ[env] = '0'
        metadata.write_text(json.dumps(base))
        namespace['_validate_kernel_compatibility'](obj, str(metadata))
        checks += 1
print(f'PASS: {checks} invalid-option and compiled-cache compatibility cases')

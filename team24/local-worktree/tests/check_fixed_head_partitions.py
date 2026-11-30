"""Run actual configuration statements and actual metadata validation via AST."""
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
demo = ast.parse((root / 'demo/qwen3/demo.py').read_text())
body = next(node.body for node in ast.walk(demo) if hasattr(node, 'body')
            and isinstance(node.body, list) and any(
                isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'lm_head_partitions'
                                                 for t in s.targets) for s in node.body))
start = next(i for i, s in enumerate(body) if isinstance(s, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'lm_head_partitions' for t in s.targets))
end = next(i + 1 for i in range(start, len(body)) if isinstance(body[i], ast.Assign)
           and any(isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant)
                   and t.slice.value == 'MPK_LM_HEAD_PARTITIONS' for t in body[i].targets))
actual_config = compile(ast.Module(body=body[start:end], type_ignores=[]), '<actual-demo-config>', 'exec')
with patch.dict(os.environ, {}, clear=True):
    for workers in (100, 102, 104, 106):
        ns = dict(os=os, vocab_size=153600, num_workers=workers,
                  args=types.SimpleNamespace(lm_head_partitions=100, do_sample=False, spec_decode=None))
        exec(actual_config, ns)
        assert ns['lm_head_partitions'] == 100 and os.environ['MPK_LM_HEAD_PARTITIONS'] == '100'
    for count, sample, spec in [(0, False, None), (96, False, None), (101, False, None),
                                (100, True, None), (100, False, 'promptlookup')]:
        ns = dict(os=os, vocab_size=153600, num_workers=104,
                  args=types.SimpleNamespace(lm_head_partitions=count, do_sample=sample, spec_decode=spec))
        try:
            exec(actual_config, ns)
            raise AssertionError('Invalid explicit configuration accepted')
        except ValueError:
            pass

source = root / 'python/mirage/mpk/persistent_kernel.py'
tree = ast.parse(source.read_text())
names = ['_gpu_local_poll', '_fast_empty_signals', '_skip_ready_sleep',
         '_stable_root_assignment', '_queue_publish_batch', '_local_reduce_ready_enabled']
functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
method = next(node for cls in tree.body if isinstance(cls, ast.ClassDef) for node in cls.body
              if isinstance(node, ast.FunctionDef) and node.name == '_validate_kernel_compatibility')
ns = dict(os=os, json=json)
exec(compile(ast.Module(body=functions + [method], type_ignores=[]), str(source), 'exec'), ns)
fields = dict(mode='offline', max_seq_length=118, max_num_batched_requests=1,
              max_num_batched_tokens=8, max_tokens_per_request=8, max_num_pages=2,
              page_size=4096, world_size=4, rank=0, cuda_cc=80)
with patch.dict(os.environ, {'MPK_LM_HEAD_PARTITIONS': '100'}, clear=True), tempfile.TemporaryDirectory() as d:
    f = Path(d) / 'metadata.json'
    for workers in (100, 104):
        obj = types.SimpleNamespace(**{k: v for k, v in fields.items() if k not in ('rank', 'cuda_cc')},
                                    num_workers=workers, num_local_schedulers=16,
                                    num_remote_schedulers=0, mpi_rank=0, target_cc=80, _model_tensors={})
        for saved_head in (None, 100, 104):
            saved = dict(fields, num_workers=workers, num_local_schedulers=16, num_remote_schedulers=0,
                         queue_policy='fifo', runtime_policy='fifo', tensor_names=[])
            if saved_head is not None:
                saved['lm_head_partitions'] = saved_head
            f.write_text(json.dumps(saved))
            expect_pass = saved_head == 100 or (saved_head is None and workers == 100)
            try:
                ns['_validate_kernel_compatibility'](obj, str(f))
                assert expect_pass, 'Incompatible head partition cache accepted'
            except ValueError as error:
                assert not expect_pass and 'lm_head_partitions' in str(error)
print('PASS: fixed head tiling for four worker capacities, invalid options and legacy/new cache compatibility')

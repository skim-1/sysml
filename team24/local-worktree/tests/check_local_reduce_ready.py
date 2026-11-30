"""CPU regression for readiness defaults and rejection of unsafe cached kernels.
Loads the actual functions via AST so this check does not require CUDA/Torch.
"""
import ast,json,os,tempfile,types
from pathlib import Path
from unittest.mock import patch
p=Path(__file__).resolve().parents[1]/'python/mirage/mpk/persistent_kernel.py'
tree=ast.parse(p.read_text())
helper=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_local_reduce_ready_enabled')
method=next(n for c in tree.body if isinstance(c,ast.ClassDef) for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='_validate_kernel_compatibility')
module=ast.Module(body=[helper,method],type_ignores=[]);ns={'os':os,'json':json};exec(compile(module,str(p),'exec'),ns)
with patch.dict(os.environ,{},clear=True):
 assert not ns['_local_reduce_ready_enabled']()
 for policy in ['dynamic','dynamic_sync','dynamic_state']:
  os.environ['MPK_RUNTIME_POLICY']=policy
  assert ns['_local_reduce_ready_enabled']()
 os.environ['MPK_LOCAL_REDUCE_READY']='0';assert not ns['_local_reduce_ready_enabled']()
 os.environ['MPK_RUNTIME_POLICY']='fifo';os.environ['MPK_LOCAL_REDUCE_READY']='1';assert ns['_local_reduce_ready_enabled']()
 os.environ['MPK_LOCAL_REDUCE_READY']='invalid'
 try:ns['_local_reduce_ready_enabled']();raise AssertionError('invalid override accepted')
 except ValueError:pass
 fields={'mode':'offline','max_seq_length':118,'max_num_batched_requests':1,'max_num_batched_tokens':8,'max_tokens_per_request':8,'max_num_pages':2,'page_size':4096,'world_size':4,'rank':0,'cuda_cc':80}
 obj=types.SimpleNamespace(**{k:v for k,v in fields.items() if k not in ['rank','cuda_cc']},mpi_rank=0,target_cc=80,_model_tensors={})
 with tempfile.TemporaryDirectory() as d:
  f=Path(d)/'metadata.json'
  old=dict(fields,queue_policy='fifo',runtime_policy='dynamic_state',lending_blocks=4,tensor_names=[])
  os.environ.pop('MPK_LOCAL_REDUCE_READY');os.environ['MPK_RUNTIME_POLICY']='dynamic_state'
  for flag in [None,False,True]:
   saved=dict(old)
   if flag is not None:saved['local_reduce_ready']=flag
   f.write_text(json.dumps(saved))
   try:
    ns['_validate_kernel_compatibility'](obj,str(f))
    assert flag is True,'unsafe cached kernel accepted'
   except ValueError as e:
    assert flag is not True and 'local_reduce_ready' in str(e)
print('PASS: dynamic readiness defaults, explicit overrides, and cached-kernel rejection')

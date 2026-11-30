"""Actual helper/defaults and compiled-cache rejection, without CUDA imports."""
from pathlib import Path
import ast,json,os,sys,tempfile,types
from unittest.mock import patch
source=Path(sys.argv[1])/'python/mirage/mpk/persistent_kernel.py'
tree=ast.parse(source.read_text());names=['_lending_chunk_rows','_unified_lending','_local_reduce_ready_enabled','_gpu_local_poll','_fast_empty_signals','_skip_ready_sleep','_stable_root_assignment','_queue_publish_batch']
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
method=next(n for c in tree.body if isinstance(c,ast.ClassDef) for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='_validate_kernel_compatibility')
ns=dict(os=os,json=json);exec(compile(ast.Module(body=functions+[method],type_ignores=[]),str(source),'exec'),ns)
with patch.dict(os.environ,{},clear=True):
 assert ns['_unified_lending']() is False
 assert ns['_lending_chunk_rows']()==0
 for value in ['invalid','-1','2','1']:
  os.environ['MPK_UNIFIED_LENDING']=value
  try:ns['_unified_lending']();raise AssertionError('unsupported setting accepted')
  except ValueError:pass
 os.environ['MPK_RUNTIME_POLICY']='dynamic_state';assert ns['_unified_lending']()
 for value in ['-1','1.0','01','1025','abc']:
  os.environ['MPK_LEND_CHUNK_ROWS']=value
  try:ns['_lending_chunk_rows']();raise AssertionError('invalid row setting accepted')
  except ValueError:pass
 for value in ['0','1','4','16','64','1024']:
  os.environ['MPK_LEND_CHUNK_ROWS']=value;assert ns['_lending_chunk_rows']()==int(value)
 os.environ['MPK_LEND_CHUNK_ROWS']='0'
 fields=dict(mode='offline',max_seq_length=118,max_num_batched_requests=1,max_num_batched_tokens=8,max_tokens_per_request=8,max_num_pages=2,page_size=4096,world_size=4,rank=0,cuda_cc=80,num_workers=104,num_local_schedulers=32,num_remote_schedulers=0)
 obj=types.SimpleNamespace(**{k:v for k,v in fields.items() if k not in ['rank','cuda_cc']},mpi_rank=0,target_cc=80,_model_tensors={})
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)/'metadata.json'
  base=dict(fields,runtime_policy='dynamic_state',queue_policy='fifo',local_reduce_ready=True,lending_blocks=4,tensor_names=[])
  for flag in [None,False,True]:
   saved=dict(base)
   if flag is not None:saved['unified_lending']=flag
   p.write_text(json.dumps(saved))
   try:ns['_validate_kernel_compatibility'](obj,str(p));assert flag is True,'wrong compiled implementation accepted'
   except ValueError as error:assert flag is not True and 'unified_lending' in str(error)
  for setting in [4,16,64]:
   os.environ['MPK_LEND_CHUNK_ROWS']=str(setting)
   for saved_rows in [None,0,4,16,64]:
    saved=dict(base,unified_lending=True)
    if saved_rows is not None:saved['lending_chunk_rows']=saved_rows
    p.write_text(json.dumps(saved))
    try:ns['_validate_kernel_compatibility'](obj,str(p));assert saved_rows==setting
    except ValueError as error:assert saved_rows!=setting and 'lending_chunk_rows' in str(error)
  os.environ['MPK_LEND_CHUNK_ROWS']='0'
  os.environ['MPK_UNIFIED_LENDING']='0';p.write_text(json.dumps(base));ns['_validate_kernel_compatibility'](obj,str(p))
  os.environ['MPK_LEND_CHUNK_ROWS']='4'
  try:ns['_lending_chunk_rows']();raise AssertionError('chunks enabled without unified lending')
  except ValueError:pass
print('PASS: defaults, row-range checks, role restrictions and compiled chunk-size cache rejection')

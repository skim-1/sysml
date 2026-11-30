"""Actual helper/cache and demo resource guard tests, without CUDA imports."""
from pathlib import Path
import ast,json,os,sys,tempfile,types
from unittest.mock import patch
root=Path(sys.argv[1]);source=root/'python/mirage/mpk/persistent_kernel.py';tree=ast.parse(source.read_text())
names=['_static_stream_mode','_trigger_metadata_mode','_single_producer_store','_ring_index_mask','_runtime_config_cold_tail','_single_local_queue','_skip_unused_epoch_work','_queue_prefetch_cap','_zero_static_entry','_assigned_profiler_scope','_identity_control','_lending_chunk_rows','_unified_lending','_local_reduce_ready_enabled','_gpu_local_poll','_fast_empty_signals','_skip_ready_sleep','_stable_root_assignment','_queue_publish_batch']
funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
method=next(n for c in tree.body if isinstance(c,ast.ClassDef) for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='_validate_kernel_compatibility')
ns=dict(os=os,json=json);exec(compile(ast.Module(body=funcs+[method],type_ignores=[]),str(source),'exec'),ns)
fields=dict(mode='offline',max_seq_length=118,max_num_batched_requests=1,max_num_batched_tokens=8,max_tokens_per_request=8,max_num_pages=2,page_size=4096,world_size=4,rank=0,cuda_cc=80,num_workers=100,num_local_schedulers=32,num_remote_schedulers=0)
obj=types.SimpleNamespace(**{k:v for k,v in fields.items() if k not in ['rank','cuda_cc']},mpi_rank=0,target_cc=80,_model_tensors={})
with patch.dict(os.environ,{},clear=True),tempfile.TemporaryDirectory() as d:
    assert ns['_identity_control']()=='none'
    for bad in ['invalid','1','zero','', 'SYNC']:
        os.environ['MPK_IDENTITY_CONTROL']=bad
        try:ns['_identity_control']();raise AssertionError('bad identity mode accepted')
        except ValueError:pass
    for mode in ['none','sync','state','zero_split','zero_unified']:
        policy='dynamic_state' if mode.startswith('zero_') else 'fifo';unified=mode=='zero_unified'
        os.environ.update(MPK_IDENTITY_CONTROL=mode,MPK_RUNTIME_POLICY=policy,MPK_QUEUE_POLICY='fifo',MPK_LENDING_BLOCKS='0',MPK_UNIFIED_LENDING=str(int(unified)),MPK_LEND_CHUNK_ROWS='0',MPK_LOCAL_REDUCE_READY='1',MPK_COMMUNICATION_BUFFERS='2')
        assert ns['_identity_control']()==mode
        base=dict(fields,runtime_policy=policy,queue_policy='fifo',local_reduce_ready=True,lending_blocks=0,unified_lending=unified,communication_buffers=2,tensor_names=[])
        p=Path(d)/'meta.json'
        for saved in [None,'none','sync','state','zero_split','zero_unified']:
            data=dict(base)
            if saved is not None:data['identity_control']=saved
            p.write_text(json.dumps(data));expected=(saved or 'none')==mode
            try:ns['_validate_kernel_compatibility'](obj,str(p));assert expected,(mode,saved)
            except ValueError as error:assert not expected and 'identity_control' in str(error)
        if mode=='none':continue
        for key,bad in [('MPK_QUEUE_POLICY','ready'),('MPK_LENDING_BLOCKS','1'),('MPK_LEND_CHUNK_ROWS','4'),('MPK_RUNTIME_POLICY','hierarchical'),('MPK_UNIFIED_LENDING','0' if unified else '1')]:
            previous=os.environ[key];os.environ[key]=bad
            try:ns['_identity_control']();raise AssertionError((mode,key,'invalid mode accepted'))
            except ValueError:pass
            os.environ[key]=previous
    os.environ.update(MPK_IDENTITY_CONTROL='none',MPK_RUNTIME_POLICY='fifo',MPK_UNIFIED_LENDING='0')
    for scope in ['off','full','scheduler']:
        os.environ['TEAM24_ASSIGNED_SM_PROFILER']='0' if scope=='off' else '1'
        os.environ['TEAM24_SM_SCHEDULER_ONLY']='1' if scope=='scheduler' else '0'
        assert ns['_assigned_profiler_scope']()==scope
        base=dict(fields,runtime_policy='fifo',queue_policy='fifo',local_reduce_ready=True,communication_buffers=2,tensor_names=[])
        for saved_scope in [None,'off','full','scheduler']:
            data=dict(base)
            if saved_scope is not None:data['assigned_profiler_scope']=saved_scope
            p.write_text(json.dumps(data));expected=(saved_scope or 'off')==scope
            try:ns['_validate_kernel_compatibility'](obj,str(p));assert expected
            except ValueError as error:assert not expected and 'assigned_profiler_scope' in str(error)
    os.environ['TEAM24_ASSIGNED_SM_PROFILER']='0'
    try:ns['_assigned_profiler_scope']();raise AssertionError('scheduler-only without profiler accepted')
    except ValueError:pass
demo=ast.parse((root/'demo/qwen3/demo.py').read_text())
condition=next(n.test for n in ast.walk(demo) if isinstance(n,ast.If) and 'minimum_loans' in ast.unparse(n.test) and any(isinstance(x,ast.Name) and x.id=='dynamic' for x in ast.walk(n.test)))
expr=compile(ast.Expression(body=condition),'<actual resource guard>','eval')
for minimum in [0,1]:
    for loans in [-1,0,1,7,8]:
        rejected=eval(expr,dict(dynamic=True,minimum_loans=minimum,args=types.SimpleNamespace(lending_blocks=loans),num_schedulers=32))
        assert rejected==(not(minimum<=loans<8))
print('PASS: actual identity helpers, invalid combinations, legacy/cache separation and zero-loan resource guard')
with patch.dict(os.environ,dict(MPK_IDENTITY_CONTROL='zero_split',MPK_RUNTIME_POLICY='dynamic_state',MPK_QUEUE_POLICY='fifo',MPK_LENDING_BLOCKS='0',MPK_UNIFIED_LENDING='0',MPK_LEND_CHUNK_ROWS='0',MPK_LOCAL_REDUCE_READY='1',MPK_COMMUNICATION_BUFFERS='2'),clear=True),tempfile.TemporaryDirectory() as d:
    path=Path(d)/'metadata.json'
    for cap in [1,4,8,16,20]:
        for entry in [0,1]:
            os.environ.update(MPK_QUEUE_PREFETCH_CAP=str(cap),MPK_ZERO_STATIC_ENTRY=str(entry))
            assert ns['_queue_prefetch_cap']()==cap and ns['_zero_static_entry']()==entry
            meta=dict(fields,runtime_policy='dynamic_state',queue_policy='fifo',local_reduce_ready=True,lending_blocks=0,unified_lending=False,communication_buffers=2,tensor_names=[],identity_control='zero_split',queue_prefetch_cap=cap,zero_static_entry=entry)
            path.write_text(json.dumps(meta));ns['_validate_kernel_compatibility'](obj,str(path))
            for field,bad in [('queue_prefetch_cap',8 if cap!=8 else 4),('zero_static_entry',1-entry)]:
                broken=dict(meta,**{field:bad});path.write_text(json.dumps(broken))
                try:ns['_validate_kernel_compatibility'](obj,str(path));raise AssertionError('incompatible compiled kernel accepted')
                except ValueError as error:assert field in str(error)
    for bad in ['0','21','-1','04','1.0','foo']:
        os.environ['MPK_QUEUE_PREFETCH_CAP']=bad
        try:ns['_queue_prefetch_cap']();raise AssertionError('invalid capacity accepted')
        except ValueError:pass
    os.environ.update(MPK_QUEUE_PREFETCH_CAP='4',MPK_QUEUE_POLICY='ready')
    try:ns['_queue_prefetch_cap']();raise AssertionError('non-FIFO prefetch control accepted')
    except ValueError:pass
    os.environ.update(MPK_QUEUE_PREFETCH_CAP='16',MPK_QUEUE_POLICY='fifo',MPK_IDENTITY_CONTROL='none',MPK_ZERO_STATIC_ENTRY='1')
    try:ns['_zero_static_entry']();raise AssertionError('unguarded static entry accepted')
    except ValueError:pass
print('PASS: prefetch capacity/entry guards and actual compiled-cache rejection')
with patch.dict(os.environ,dict(MPK_IDENTITY_CONTROL='zero_split',MPK_RUNTIME_POLICY='dynamic_state',MPK_QUEUE_POLICY='fifo',MPK_LENDING_BLOCKS='0',MPK_UNIFIED_LENDING='0',MPK_LEND_CHUNK_ROWS='0',MPK_LOCAL_REDUCE_READY='1',MPK_COMMUNICATION_BUFFERS='2'),clear=True),tempfile.TemporaryDirectory() as d:
    path=Path(d)/'metadata.json'
    for single in [0,1]:
        for skip in [0,1]:
            os.environ.update(MPK_SINGLE_LOCAL_QUEUE=str(single),MPK_SKIP_UNUSED_EPOCH_WORK=str(skip))
            assert ns['_single_local_queue']()==single and ns['_skip_unused_epoch_work']()==skip
            meta=dict(fields,runtime_policy='dynamic_state',queue_policy='fifo',local_reduce_ready=True,lending_blocks=0,unified_lending=False,communication_buffers=2,tensor_names=[],identity_control='zero_split',single_local_queue=single,skip_unused_epoch_work=skip)
            path.write_text(json.dumps(meta));ns['_validate_kernel_compatibility'](obj,str(path))
            for field,bad in [('single_local_queue',1-single),('skip_unused_epoch_work',1-skip)]:
                path.write_text(json.dumps(dict(meta,**{field:bad})))
                try:ns['_validate_kernel_compatibility'](obj,str(path));raise AssertionError('wrong specialized binary accepted')
                except ValueError as error:assert field in str(error)
    os.environ.update(MPK_SINGLE_LOCAL_QUEUE='1',MPK_SKIP_UNUSED_EPOCH_WORK='0',MPK_RUNTIME_POLICY='fifo',MPK_IDENTITY_CONTROL='none')
    assert ns['_single_local_queue']()==1
    os.environ['MPK_SKIP_UNUSED_EPOCH_WORK']='1'
    try:ns['_skip_unused_epoch_work']();raise AssertionError('unused-epoch flag without zero borrowers accepted')
    except ValueError:pass
    os.environ.update(MPK_SINGLE_LOCAL_QUEUE='1',MPK_QUEUE_POLICY='ready')
    try:ns['_single_local_queue']();raise AssertionError('non-FIFO specialization accepted')
    except ValueError:pass
print('PASS: specialization scope and actual cache-compatibility guards')
with patch.dict(os.environ,dict(MPK_IDENTITY_CONTROL='zero_split',MPK_RUNTIME_POLICY='dynamic_state',MPK_QUEUE_POLICY='fifo',MPK_LENDING_BLOCKS='0',MPK_UNIFIED_LENDING='0',MPK_LEND_CHUNK_ROWS='0',MPK_LOCAL_REDUCE_READY='1',MPK_COMMUNICATION_BUFFERS='2',MPK_RUNTIME_CONFIG_COLD_TAIL='1'),clear=True),tempfile.TemporaryDirectory() as d:
    assert ns['_runtime_config_cold_tail']()==1
    meta=dict(fields,runtime_policy='dynamic_state',queue_policy='fifo',local_reduce_ready=True,lending_blocks=0,unified_lending=False,communication_buffers=2,tensor_names=[],identity_control='zero_split',runtime_config_cold_tail=1)
    path=Path(d)/'metadata.json';path.write_text(json.dumps(meta));ns['_validate_kernel_compatibility'](obj,str(path))
    meta['runtime_config_cold_tail']=0;path.write_text(json.dumps(meta))
    try:ns['_validate_kernel_compatibility'](obj,str(path));raise AssertionError('incompatible struct layout accepted')
    except ValueError as error:assert 'runtime_config_cold_tail' in str(error)
    os.environ.update(MPK_IDENTITY_CONTROL='none',MPK_RUNTIME_POLICY='fifo')
    try:ns['_runtime_config_cold_tail']();raise AssertionError('unguarded layout accepted')
    except ValueError:pass
print('PASS: RuntimeConfig layout scope and actual ABI cache guard')

with patch.dict(os.environ,dict(MPK_QUEUE_POLICY='fifo',MPK_RUNTIME_POLICY='dynamic_state',MPK_IDENTITY_CONTROL='zero_split',MPK_LENDING_BLOCKS='0',MPK_UNIFIED_LENDING='0',MPK_LEND_CHUNK_ROWS='0'),clear=True), tempfile.TemporaryDirectory() as d:
 for mask in [0,1,2,3]:
  os.environ['MPK_RING_INDEX_MASK']=str(mask);assert ns['_ring_index_mask']()==mask
  meta=dict(fields,runtime_policy='dynamic_state',identity_control='zero_split',queue_policy='fifo',local_reduce_ready=True,lending_blocks=0,unified_lending=False,communication_buffers=1,tensor_names=[],ring_index_mask=mask)
  fn=Path(d)/'meta.json';fn.write_text(json.dumps(meta));ns['_validate_kernel_compatibility'](obj,str(fn))
  meta['ring_index_mask']=(mask+1)%4;fn.write_text(json.dumps(meta))
  try:ns['_validate_kernel_compatibility'](obj,str(fn));raise AssertionError('wrong compiled queue indexing accepted')
  except ValueError as e:assert 'ring_index_mask' in str(e)
 for value in ['-1','4','yes']:
  os.environ['MPK_RING_INDEX_MASK']=value
  try:ns['_ring_index_mask']();raise AssertionError('bad index scope')
  except ValueError:pass
print('PASS: actual ring scope and cache-compatibility guards')

with patch.dict(os.environ,dict(MPK_QUEUE_POLICY='fifo',MPK_RUNTIME_POLICY='dynamic_state',MPK_IDENTITY_CONTROL='zero_split',MPK_LENDING_BLOCKS='0',MPK_UNIFIED_LENDING='0',MPK_LEND_CHUNK_ROWS='0'),clear=True), tempfile.TemporaryDirectory() as d:
 for flag in [0,1]:
  os.environ['MPK_SINGLE_PRODUCER_STORE']=str(flag);assert ns['_single_producer_store']()==flag
  meta=dict(fields,runtime_policy='dynamic_state',identity_control='zero_split',queue_policy='fifo',local_reduce_ready=True,lending_blocks=0,unified_lending=False,communication_buffers=1,tensor_names=[],single_producer_store=flag)
  fn=Path(d)/'meta.json';fn.write_text(json.dumps(meta));ns['_validate_kernel_compatibility'](obj,str(fn))
  meta['single_producer_store']=1-flag;fn.write_text(json.dumps(meta))
  try:ns['_validate_kernel_compatibility'](obj,str(fn));raise AssertionError('wrong signaling implementation loaded')
  except ValueError as e:assert 'single_producer_store' in str(e)
 os.environ.update(MPK_SINGLE_PRODUCER_STORE='1',MPK_LOCAL_REDUCE_READY='0')
 try:ns['_single_producer_store']();raise AssertionError('missing local guard accepted')
 except ValueError:pass
 os.environ.update(MPK_LOCAL_REDUCE_READY='1',MPK_FAST_EMPTY_SIGNALS='1')
 try:ns['_single_producer_store']();raise AssertionError('mixed fast path accepted')
 except ValueError:pass
print('PASS: single-store scope and actual cache compatibility')

with patch.dict(os.environ,dict(MPK_QUEUE_POLICY='fifo',MPK_RUNTIME_POLICY='dynamic_state',MPK_IDENTITY_CONTROL='zero_split',MPK_LENDING_BLOCKS='0',MPK_UNIFIED_LENDING='0',MPK_LEND_CHUNK_ROWS='0',MPK_LOCAL_REDUCE_READY='1',MPK_COMMUNICATION_BUFFERS='2'),clear=True), tempfile.TemporaryDirectory() as d:
 for mode in range(5):
  store=int(mode==3);os.environ.update(MPK_TRIGGER_METADATA_MODE=str(mode),MPK_SINGLE_PRODUCER_STORE=str(store))
  assert ns['_trigger_metadata_mode']()==mode
  meta=dict(fields,runtime_policy='dynamic_state',identity_control='zero_split',queue_policy='fifo',local_reduce_ready=True,lending_blocks=0,unified_lending=False,communication_buffers=2,tensor_names=[],single_producer_store=store,trigger_metadata_mode=mode)
  fn=Path(d)/'meta.json';fn.write_text(json.dumps(meta));ns['_validate_kernel_compatibility'](obj,str(fn))
  for wrong in range(5):
   if wrong==mode:continue
   fn.write_text(json.dumps(dict(meta,trigger_metadata_mode=wrong)))
   try:ns['_validate_kernel_compatibility'](obj,str(fn));raise AssertionError('wrong metadata implementation accepted')
   except ValueError as e:assert 'trigger_metadata_mode' in str(e)
 for raw in ['-1','5','01','','yes']:
  os.environ['MPK_TRIGGER_METADATA_MODE']=raw
  try:ns['_trigger_metadata_mode']();raise AssertionError('invalid metadata mode accepted')
  except ValueError:pass
 for mode,store in [(1,1),(2,1),(3,0),(4,1)]:
  os.environ.update(MPK_TRIGGER_METADATA_MODE=str(mode),MPK_SINGLE_PRODUCER_STORE=str(store))
  try:ns['_trigger_metadata_mode']();raise AssertionError('inconsistent signaling mode')
  except ValueError:pass
 os.environ.update(MPK_TRIGGER_METADATA_MODE='1',MPK_SINGLE_PRODUCER_STORE='0',MPK_LOCAL_REDUCE_READY='0')
 try:ns['_trigger_metadata_mode']();raise AssertionError('missing guard accepted')
 except ValueError:pass
print('PASS: all metadata variants, incompatible cached binaries and invalid combinations')

with patch.dict(os.environ,dict(MPK_QUEUE_POLICY='fifo',MPK_RUNTIME_POLICY='dynamic_state',MPK_IDENTITY_CONTROL='zero_split',MPK_LENDING_BLOCKS='0',MPK_UNIFIED_LENDING='0',MPK_LEND_CHUNK_ROWS='0',MPK_LOCAL_REDUCE_READY='1',MPK_COMMUNICATION_BUFFERS='2'),clear=True),tempfile.TemporaryDirectory() as d:
 for mode in range(3):
  os.environ.update(MPK_STATIC_STREAM_MODE=str(mode),MPK_STABLE_ROOT_ASSIGNMENT=str(int(mode>0)))
  assert ns['_static_stream_mode']()==mode
  meta=dict(fields,runtime_policy='dynamic_state',identity_control='zero_split',queue_policy='fifo',local_reduce_ready=True,lending_blocks=0,unified_lending=False,communication_buffers=2,tensor_names=[],static_stream_mode=mode,stable_root_assignment=mode>0)
  f=Path(d)/'meta.json';f.write_text(json.dumps(meta));ns['_validate_kernel_compatibility'](obj,str(f))
  f.write_text(json.dumps(dict(meta,static_stream_mode=(mode+1)%3)))
  try:ns['_validate_kernel_compatibility'](obj,str(f));raise AssertionError('wrong stream binary loaded')
  except ValueError as e:assert 'static_stream_mode' in str(e)
 for raw in ['-1','3','01','yes']:
  os.environ['MPK_STATIC_STREAM_MODE']=raw
  try:ns['_static_stream_mode']();raise AssertionError('invalid stream mode')
  except ValueError:pass
 os.environ.update(MPK_STATIC_STREAM_MODE='2',MPK_STABLE_ROOT_ASSIGNMENT='0')
 try:ns['_static_stream_mode']();raise AssertionError('rotating root incorrectly accepted')
 except ValueError:pass
 os.environ.update(MPK_STABLE_ROOT_ASSIGNMENT='1',MPK_ZERO_STATIC_ENTRY='1')
 try:ns['_static_stream_mode']();raise AssertionError('mixed entry experiment accepted')
 except ValueError:pass
print('PASS: static stream mode scopes, actual cached-binary mismatch rejection, and required stable-root control')

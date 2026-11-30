"""Opt-in chunked lending, applied to the frozen unified-lending source."""
from pathlib import Path
import os,sys

root=Path(sys.argv[1]); changes={}
def one(s,a,b):
    assert s.count(a)==1,(a,s.count(a)); return s.replace(a,b,1)
p=root/'include/mirage/persistent_kernel/runtime_header.h';s=p.read_text()
s=one(s,'  unsigned dynamic_epochs;','''  unsigned dynamic_epochs;
#ifdef MPK_LEND_CHUNK_ROWS
  unsigned long long *dynamic_chunk_ends;
  unsigned dynamic_chunks_per_epoch;
#endif''');changes[p]=s
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'#include "unified_lending.cuh"','''#ifdef MPK_LEND_CHUNK_ROWS
#include "chunked_lending.cuh"
#else
#include "unified_lending.cuh"
#endif''')
s=one(s,'    config.dynamic_epoch_ends[i] = 0;','''    config.dynamic_epoch_ends[i] = 0;
#ifdef MPK_LEND_CHUNK_ROWS
  for (size_t i=blockIdx.x*blockDim.x+threadIdx.x;
       i<static_cast<size_t>(config.dynamic_epochs)*config.dynamic_chunks_per_epoch*config.num_workers;
       i+=blockDim.x*gridDim.x)
    config.dynamic_chunk_ends[i]=0;
#endif''')
needle='''  global_runtime_config.dynamic_epochs = static_cast<unsigned>(max_seq_length) + 1;'''
s=one(s,needle,needle+'''
#ifdef MPK_LEND_CHUNK_ROWS
  static_assert(MPK_LEND_CHUNK_ROWS>0);
  size_t launch_count=0, launch_tasks=0;
  for (auto const &event:all_events) {
    if (event.event_type==EVENT_LAUNCH_DEPENDENT_TASKS) {
      ++launch_count;
      if (event.first_task_id!=2 || event.last_task_id!=all_fulltasks.size())
        throw std::invalid_argument("chunked lending requires one full-graph launch");
      launch_tasks=event.last_task_id-event.first_task_id;
    }
  }
  if (launch_count!=1 || launch_tasks==0)
    throw std::invalid_argument("chunked lending requires one nonempty graph launch");
  size_t lender_sid=(scheduler_blocks-MPK_LENDING_BLOCKS)*SCHEDULERS_PER_BLOCK;
  size_t partition_q=num_workers/num_local_schedulers, partition_r=num_workers%num_local_schedulers;
  size_t lender_start=lender_sid<partition_r ? (partition_q+1)*lender_sid : partition_q*lender_sid+partition_r;
  if (static_cast<unsigned long long>(num_workers-MPK_LENDING_BLOCKS)<lender_start)
    throw std::invalid_argument("borrowed queues must be owned by lending schedulers");
  size_t launch_rows=(launch_tasks+num_workers-1)/num_workers;
  global_runtime_config.dynamic_chunks_per_epoch=
      static_cast<unsigned>((launch_rows+MPK_LEND_CHUNK_ROWS-1)/MPK_LEND_CHUNK_ROWS);
  global_runtime_config.dynamic_chunk_ends=gpu_malloc<unsigned long long>(
      static_cast<size_t>(global_runtime_config.dynamic_epochs)*
      global_runtime_config.dynamic_chunks_per_epoch*num_workers*sizeof(unsigned long long));
#endif''')
s=one(s,'  gpu_free(global_runtime_config.dynamic_epoch_ends);','''  gpu_free(global_runtime_config.dynamic_epoch_ends);
#ifdef MPK_LEND_CHUNK_ROWS
  gpu_free(global_runtime_config.dynamic_chunk_ends);
#endif''');changes[p]=s
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _unified_lending():','''def _lending_chunk_rows():
    setting=os.environ.get("MPK_LEND_CHUNK_ROWS", "0")
    if not setting.isdigit() or str(int(setting))!=setting or not 0<=int(setting)<=1024:
        raise ValueError("MPK_LEND_CHUNK_ROWS must be an integer from 0 to 1024")
    rows=int(setting)
    if rows and not _unified_lending():
        raise ValueError("Chunked lending requires MPK_UNIFIED_LENDING=1")
    return rows


def _unified_lending():''')
s=one(s,'        *(["-DMPK_UNIFIED_LENDING"] if _unified_lending() else []),','''        *(["-DMPK_UNIFIED_LENDING"] if _unified_lending() else []),
        *([f"-DMPK_LEND_CHUNK_ROWS={_lending_chunk_rows()}"] if _lending_chunk_rows() else []),''')
s=one(s,'            "unified_lending": _unified_lending(),','''            "unified_lending": _unified_lending(),
            "lending_chunk_rows": _lending_chunk_rows(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("lending_chunk_rows", 0)!=_lending_chunk_rows():
            errors.append("lending_chunk_rows: compiled chunk size mismatch")
''');changes[p]=s
changes[root/'include/mirage/persistent_kernel/chunked_lending.cuh']=Path(__file__).with_name('chunked_lending.cuh').read_text()
for p,s in changes.items():
    tmp=p.with_name(p.name+'.chunked-tmp');tmp.write_text(s);os.replace(tmp,p)
print('Applied opt-in chunked lending:',root)

"""Const-reference/grid-constant runtime configuration; no tensor/task edits."""
from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 t=p.with_name(p.name+'.config-tmp');t.write_text(s);os.replace(t,p)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _trigger_metadata_mode():','''def _config_storage_mode():
    raw=os.environ.get("MPK_CONFIG_STORAGE_MODE","0")
    if raw not in ("0","1","2","3"):raise ValueError("Invalid config_storage_mode")
    mode=int(raw)
    if mode:
        if _identity_control()!="zero_split" or os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":
            raise ValueError("config_storage_mode requires zero-lending FIFO")
        if not _local_reduce_ready_enabled() or _trigger_metadata_mode() or _single_producer_store() or _fast_empty_signals() or _gpu_local_poll() or os.environ.get("MPK_GLOBAL_EVENT_OPS_MASK","0")!="0":
            raise ValueError("config_storage_mode cannot mix with other counter experiments")
    return mode


def _trigger_metadata_mode():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        "-DMPK_CONFIG_STORAGE_MODE="+str(_config_storage_mode()),''')
s=one(s,'            "trigger_metadata_mode": _trigger_metadata_mode(),','''            "trigger_metadata_mode": _trigger_metadata_mode(),
            "config_storage_mode": _config_storage_mode(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("config_storage_mode",0)!=_config_storage_mode():
            errors.append("config_storage_mode: compiled config ABI mismatch")
''')
s=one(s,'  int metadata_mode=MPK_TRIGGER_METADATA_MODE;','''  PyObject *config_proof=Py_BuildValue("(iiii)",MPK_CONFIG_STORAGE_MODE,
      static_cast<int>(std::is_reference<MpkRuntimeConfigArgument>::value),
      static_cast<int>((MPK_CONFIG_STORAGE_MODE&2)!=0),static_cast<int>(sizeof(RuntimeConfig)));
  PyDict_SetItemString(result,"compiled_config_storage_mode",config_proof);Py_DECREF(config_proof);
  int metadata_mode=MPK_TRIGGER_METADATA_MODE;''');save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'#include "queue_ring_index.h"','''#include "queue_ring_index.h"
#include <type_traits>
#ifndef MPK_CONFIG_STORAGE_MODE
#define MPK_CONFIG_STORAGE_MODE 0
#endif
#if MPK_CONFIG_STORAGE_MODE<0 || MPK_CONFIG_STORAGE_MODE>3
#error "Invalid configuration storage mode"
#endif
#if (MPK_CONFIG_STORAGE_MODE&1)!=0
using MpkRuntimeConfigArgument=RuntimeConfig const&;
#else
using MpkRuntimeConfigArgument=RuntimeConfig;
#endif
static_assert(std::is_reference<MpkRuntimeConfigArgument>::value==((MPK_CONFIG_STORAGE_MODE&1)!=0),"Config argument type mismatch");
#if (MPK_CONFIG_STORAGE_MODE&2)!=0
#define MPK_PERSISTENT_CONFIG_PARAMETER const __grid_constant__ RuntimeConfig config
#else
#define MPK_PERSISTENT_CONFIG_PARAMETER RuntimeConfig config
#endif''')
for name in ['terminate_schedulers','worker_checker','scheduler_checker','persistent_checker','execute_worker','hierarchical_admission','execute_scheduler']:
 s=one(s,name+'(RuntimeConfig config',name+'(MpkRuntimeConfigArgument config')
s=one(s,'persistent_kernel(RuntimeConfig config)','persistent_kernel(MPK_PERSISTENT_CONFIG_PARAMETER)');save(p,s)
p=root/'include/mirage/persistent_kernel/dynamic_roles.cuh';s=p.read_text();s=one(s,'    RuntimeConfig config, int scheduler_block','    MpkRuntimeConfigArgument config, int scheduler_block');save(p,s)
print('Applied configuration storage modes:',root)

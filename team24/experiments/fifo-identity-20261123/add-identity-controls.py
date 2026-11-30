"""Opt-in diagnostics preserving FIFO resource counts and control routing."""
from pathlib import Path
import os,sys
root=Path(sys.argv[1]);changes={}
def one(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _lending_chunk_rows():','''def _identity_control():
    mode=os.environ.get("MPK_IDENTITY_CONTROL","none")
    if mode not in ("none","sync","state","zero_split","zero_unified"):
        raise ValueError("Invalid MPK_IDENTITY_CONTROL")
    if mode=="none": return mode
    if os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo" or os.environ.get("MPK_LEND_CHUNK_ROWS","0")!="0":
        raise ValueError("Identity controls require FIFO and no chunking")
    if os.environ.get("MPK_LENDING_BLOCKS","0")!="0":
        raise ValueError("Identity controls require zero lending blocks")
    expected="dynamic_state" if mode.startswith("zero_") else "fifo"
    if os.environ.get("MPK_RUNTIME_POLICY","fifo")!=expected:
        raise ValueError("Identity control runtime policy mismatch")
    unified="1" if mode=="zero_unified" else "0"
    if os.environ.get("MPK_UNIFIED_LENDING","0")!=unified:
        raise ValueError("Identity control worker path mismatch")
    return mode


def _lending_chunk_rows():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *({"none":[], "sync":["-DMPK_SYNC_PREPARE"],
           "state":["-DMPK_EXPLICIT_WORKER_STATE"],
           "zero_split":["-DMPK_ALLOW_ZERO_LENDING"],
           "zero_unified":["-DMPK_ALLOW_ZERO_LENDING"]}[_identity_control()]),''')
s=one(s,'            "unified_lending": _unified_lending(),','''            "unified_lending": _unified_lending(),
            "identity_control": _identity_control(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("identity_control","none")!=_identity_control():
            errors.append("identity_control: compiled diagnostic mismatch")
''');changes[p]=s
p=root/'demo/qwen3/demo.py';s=p.read_text()
s=one(s,'    os.environ["MPK_COMMUNICATION_BUFFERS"] = str(args.communication_buffers)','''    os.environ["MPK_COMMUNICATION_BUFFERS"] = str(args.communication_buffers)
    from mirage.mpk.persistent_kernel import _identity_control
    identity_control=_identity_control()
    minimum_loans=0 if identity_control.startswith("zero_") else 1''')
s=one(s,'and args.lending_blocks < 1:', 'and args.lending_blocks < minimum_loans:')
s=one(s,'if dynamic and not (0 < args.lending_blocks < num_schedulers // 4):','if dynamic and not (minimum_loans <= args.lending_blocks < num_schedulers // 4):')
changes[p]=s
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'#if defined(MPK_DYNAMIC_ROLES) || defined(MPK_HIERARCHICAL) || defined(MPK_COORDINATOR_FIFO)\n            if (!use_bcast_queue) sched_id = 0;', '''#if (defined(MPK_DYNAMIC_ROLES) || defined(MPK_HIERARCHICAL) || defined(MPK_COORDINATOR_FIFO)) && !defined(MPK_ALLOW_ZERO_LENDING)
            if (!use_bcast_queue) sched_id = 0;''')
s=one(s,'''    execute_worker(config);
    SM_W_END(0);
  } else {
    execute_scheduler(config, -(SCHEDULERS_PER_BLOCK * config.num_workers));''','''#ifdef MPK_EXPLICIT_WORKER_STATE
    execute_worker(config, worker_state);
#else
    execute_worker(config);
#endif
    SM_W_END(0);
  } else {
    execute_scheduler(config, -(SCHEDULERS_PER_BLOCK * config.num_workers));''')
s=one(s,'  if (MPK_LENDING_BLOCKS < 1 || MPK_LENDING_BLOCKS >= scheduler_blocks ||','''#ifdef MPK_ALLOW_ZERO_LENDING
  static_assert(MPK_LENDING_BLOCKS==0,"Identity control requires zero lenders");
  constexpr int minimum_lending=0;
#else
  constexpr int minimum_lending=1;
#endif
  if (MPK_LENDING_BLOCKS < minimum_lending || MPK_LENDING_BLOCKS >= scheduler_blocks ||''')
changes[p]=s
for p,s in changes.items():
    tmp=p.with_name(p.name+'.identity-tmp');tmp.write_text(s);os.replace(tmp,p)
print('Applied isolated identity diagnostics:',root)

"""Assigned SM-profiler scheduler-only call sites; library stays unmodified."""
from pathlib import Path
import os,sys
root=Path(sys.argv[1]);changes={}
def one(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
p=root/'include/mirage/persistent_kernel/assigned_sm_hooks.cuh';s=p.read_text()
a='''#define SM_W_START(n) sm_profiler_event_start(TEAM24_WBUF, n, threadIdx.x == 0)
#define SM_W_END(n) sm_profiler_event_end(TEAM24_WBUF, n, threadIdx.x == 0)
#define SM_W_INSTANT(n) sm_profiler_event_instant(TEAM24_WBUF, n, threadIdx.x == 0)'''
b='''#ifdef TEAM24_SM_SCHEDULER_ONLY
#define SM_W_START(n) ((void)0)
#define SM_W_END(n) ((void)0)
#define SM_W_INSTANT(n) ((void)0)
#else
'''+a+'''
#endif'''
s=one(s,a,b);changes[p]=s
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _identity_control():','''def _assigned_profiler_scope():
    setting=os.environ.get("TEAM24_SM_SCHEDULER_ONLY","0")
    if setting not in ("0","1"):
        raise ValueError("TEAM24_SM_SCHEDULER_ONLY must be 0 or 1")
    enabled=os.environ.get("TEAM24_ASSIGNED_SM_PROFILER")=="1"
    if setting=="1" and not enabled:
        raise ValueError("Scheduler-only scope requires the assigned profiler")
    return "scheduler" if setting=="1" else "full" if enabled else "off"


def _identity_control():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *(["-DTEAM24_SM_SCHEDULER_ONLY"] if _assigned_profiler_scope()=="scheduler" else []),''')
s=one(s,'            "identity_control": _identity_control(),','''            "identity_control": _identity_control(),
            "assigned_profiler_scope": _assigned_profiler_scope(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("assigned_profiler_scope","off")!=_assigned_profiler_scope():
            errors.append("assigned_profiler_scope: compiled instrumentation mismatch")
''');changes[p]=s
for p,s in changes.items():
    tmp=p.with_name(p.name+'.scope-tmp');tmp.write_text(s);os.replace(tmp,p)
print('Added scheduler-only call-site scope and cache separation:',root)

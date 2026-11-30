"""Isolated experiment: avoid sleeping after a successful local counter check."""
from pathlib import Path
import os,sys
r=Path(sys.argv[1]);changes={}
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
p=r/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text();s=one(s,'''            actual_counts =
                ld_acquire_sys_u64(&config.all_event_counters[event_index]);
            __nanosleep(10);''','''            actual_counts =
                ld_acquire_sys_u64(&config.all_event_counters[event_index]);
#ifdef MPK_SKIP_READY_SLEEP
            if (actual_counts < needed_counts)
#endif
              __nanosleep(10);''');changes[p]=s
p=r/'python/mirage/mpk/persistent_kernel.py';s=p.read_text();s=one(s,'def _stable_root_assignment():','''def _skip_ready_sleep():
    setting = os.environ.get("MPK_SKIP_READY_SLEEP", "0")
    if setting not in ("0", "1"):
        raise ValueError("MPK_SKIP_READY_SLEEP must be 0 or 1")
    return setting == "1"


def _stable_root_assignment():''');s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *(["-DMPK_SKIP_READY_SLEEP"] if _skip_ready_sleep() else []),''');s=one(s,'            "stable_root_assignment": _stable_root_assignment(),','''            "stable_root_assignment": _stable_root_assignment(),
            "skip_ready_sleep": _skip_ready_sleep(),''');s=one(s,'        errors = []\n','''        errors = []
        if saved.get("skip_ready_sleep", False) != _skip_ready_sleep():
            errors.append("skip_ready_sleep: compiled polling policy mismatch")
''');changes[p]=s
for p,s in changes.items():
 tmp=p.with_name(p.name+'.sleep-tmp');tmp.write_text(s);os.replace(tmp,p)
print('Conditional-success polling sleep experiment installed:',r)

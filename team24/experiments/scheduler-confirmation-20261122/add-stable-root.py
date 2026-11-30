"""Isolated scheduling experiment: control tasks do not rotate compute placement."""
from pathlib import Path
import os,sys
r=Path(sys.argv[1]);changes={}
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
p=r/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text();a='''          next_worker = (next_worker == my_last_worker - 1) ? my_first_worker
                                                            : next_worker + 1;
        }
        SM_S_END(7);''';b='''#ifndef MPK_STABLE_ROOT_ASSIGNMENT
          next_worker = (next_worker == my_last_worker - 1) ? my_first_worker
                                                            : next_worker + 1;
#endif
        }
        SM_S_END(7);''';changes[p]=one(s,a,b)
p=r/'python/mirage/mpk/persistent_kernel.py';s=p.read_text();s=one(s,'def _queue_publish_batch():','''def _stable_root_assignment():
    setting = os.environ.get("MPK_STABLE_ROOT_ASSIGNMENT", "0")
    if setting not in ("0", "1"):
        raise ValueError("MPK_STABLE_ROOT_ASSIGNMENT must be 0 or 1")
    return setting == "1"


def _queue_publish_batch():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *(["-DMPK_STABLE_ROOT_ASSIGNMENT"] if _stable_root_assignment() else []),''')
s=one(s,'            "queue_publish_batch": _queue_publish_batch(),','''            "queue_publish_batch": _queue_publish_batch(),
            "stable_root_assignment": _stable_root_assignment(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("stable_root_assignment", False) != _stable_root_assignment():
            errors.append("stable_root_assignment: compiled placement policy mismatch")
''');changes[p]=s
for p,s in changes.items():
 tmp=p.with_name(p.name+'.root-tmp');tmp.write_text(s);os.replace(tmp,p)
print('Control-independent round-robin experiment installed:',r)

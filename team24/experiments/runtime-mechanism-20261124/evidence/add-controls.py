"""Scheduling-runtime controls only; no task/tensor/math transformations."""
from pathlib import Path
import os,sys
root=Path(sys.argv[1]);changes={}
def one(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _identity_control():','''def _queue_prefetch_cap():
    value=os.environ.get("MPK_QUEUE_PREFETCH_CAP","16")
    if not value.isdigit() or str(int(value))!=value or not 1<=int(value)<=20:
        raise ValueError("MPK_QUEUE_PREFETCH_CAP must be an integer from 1 to 20")
    if int(value)!=16 and os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":
        raise ValueError("Prefetch experiment requires FIFO")
    return int(value)


def _zero_static_entry():
    value=os.environ.get("MPK_ZERO_STATIC_ENTRY","0")
    if value not in ("0","1"):raise ValueError("Invalid MPK_ZERO_STATIC_ENTRY")
    if value=="1" and _identity_control()!="zero_split":
        raise ValueError("Static entry control requires zero_split identity")
    return int(value)


def _identity_control():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        f"-DMPK_QUEUE_PREFETCH_CAP={_queue_prefetch_cap()}",
        *(["-DMPK_ZERO_STATIC_ENTRY"] if _zero_static_entry() else []),''')
s=one(s,'            "identity_control": _identity_control(),','''            "identity_control": _identity_control(),
            "queue_prefetch_cap": _queue_prefetch_cap(),
            "zero_static_entry": _zero_static_entry(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("queue_prefetch_cap",16)!=_queue_prefetch_cap():
            errors.append("queue_prefetch_cap: compiled buffer mismatch")
        if saved.get("zero_static_entry",0)!=_zero_static_entry():
            errors.append("zero_static_entry: compiled entry mismatch")
''')
s=one(s,'  PyObject *result = PyDict_New();\n','''  PyObject *result = PyDict_New();
#ifdef MPK_EXPLICIT_WORKER_STATE
  int entry = 0;
#ifdef MPK_ZERO_STATIC_ENTRY
  entry = 1;
#endif
  PyObject *compiled_config = Py_BuildValue("(iii)", MPK_QUEUE_PREFETCH_CAP, MPK_STATE_SLOTS, entry);
  PyDict_SetItemString(result, "worker_queue_compiled_cap_slots_and_entry", compiled_config);
  Py_DECREF(compiled_config);
#endif
''');changes[p]=s
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'#ifdef MPK_EXPLICIT_WORKER_STATE\nconstexpr int MPK_STATE_SLOTS', '''#ifndef MPK_QUEUE_PREFETCH_CAP
#define MPK_QUEUE_PREFETCH_CAP 16
#endif
static_assert(MPK_QUEUE_PREFETCH_CAP>=1 && MPK_QUEUE_PREFETCH_CAP<=20);
#if defined(MPK_ZERO_STATIC_ENTRY) && (!defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0)
#error "Static worker entry requires the zero-lending identity control"
#endif
#ifdef MPK_EXPLICIT_WORKER_STATE
constexpr int MPK_STATE_SLOTS''')
s=one(s,'static_cast<int>(sizeof(TaskDesc) + sizeof(TaskId)), 16);',
        'static_cast<int>(sizeof(TaskDesc) + sizeof(TaskId)), MPK_QUEUE_PREFETCH_CAP);')
s=one(s,'(int)(sizeof(TaskDesc) + sizeof(TaskId)),\n      16);',
        '(int)(sizeof(TaskDesc) + sizeof(TaskId)),\n      MPK_QUEUE_PREFETCH_CAP);')
needle='''#ifdef MPK_DYNAMIC_ROLES
  int base_workers = config.num_workers - MPK_LENDING_BLOCKS;'''
s=one(s,needle,'''#if defined(MPK_DYNAMIC_ROLES) && !defined(MPK_ZERO_STATIC_ENTRY)
  int base_workers = config.num_workers - MPK_LENDING_BLOCKS;''')
# Allocation/reset/publication paths remain untouched. Only the unused lender
# branch disappears from the kernel entry when loans are statically zero.
changes[p]=s
for p,s in changes.items():
    tmp=p.with_name(p.name+'.mechanism-tmp');tmp.write_text(s);os.replace(tmp,p)
print('Applied isolated prefetch-cap and zero-worker-entry controls:',root)

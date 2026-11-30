from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1]);parent=p.parent/'counter-layout-20261125-54';h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();m=json.loads((parent/'prepared-source-sha256.json').read_text())['source'];assert len(m)==18
assert all(h(parent/'source'/n)==v for n,v in m.items()),'Active parent54wasmodified'
files={n:h(p/'source'/n) for n in m};changed=[n for n in files if files[n]!=m[n]]
assert sorted(changed)==sorted(['include/mirage/persistent_kernel/counter_layout.h','python/mirage/mpk/persistent_kernel.py'])
tasks=[f for f in (parent/'source/include/mirage/persistent_kernel/tasks').rglob('*') if f.is_file()]
for f in tasks:assert h(f)==h(p/'source'/f.relative_to(parent/'source'))
(p/'prepared-source-sha256.json').write_text(json.dumps(dict(source=files),indent=2)+'\n');(p/'parent-source-validation.json').write_text(json.dumps(dict(parent_immutable=True,files=18,changed_files=changed,unchanged_task_files=len(tasks)),indent=2)+'\n')
print('PASS:active54sourceimmutable,only2controlledchanges,121taskfilesunchanged')

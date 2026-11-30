from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1]);parent=p.parent/'trigger-metadata-20261125-34'
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
manifest=json.loads((parent/'source-sha256.json').read_text())['source']
assert all(h(parent/'source'/n)==v for n,v in manifest.items()),'Parent modified'
files={n:h(p/'source'/n) for n in list(manifest)+['include/mirage/persistent_kernel/local_counter_width.h']}
changed=[n for n,v in files.items() if n not in manifest or v!=manifest[n]]
assert sorted(changed)==sorted(['include/mirage/persistent_kernel/persistent_kernel.cuh','include/mirage/persistent_kernel/mpk_atoms.cuh','include/mirage/persistent_kernel/local_counter_width.h','python/mirage/mpk/persistent_kernel.py']),changed
headers=list((parent/'source/include/mirage/persistent_kernel/tasks').rglob('*'))
headers=[f for f in headers if f.is_file()];assert headers,'Missing task headers'
for f in headers:assert h(f)==h(p/'source'/f.relative_to(parent/'source')),f
(p/'prepared-source-sha256.json').write_text(json.dumps(dict(source=files),indent=2)+'\n')
(p/'parent-source-validation.json').write_text(json.dumps(dict(parent_immutable=True,files=len(files),changed_files=changed,unchanged_task_files=len(headers),runtime_header_sha256=files['include/mirage/persistent_kernel/runtime_header.h']),indent=2)+'\n')
print('Source audit passed',len(files),'frozen files;',len(headers),'unchanged task files;',changed)

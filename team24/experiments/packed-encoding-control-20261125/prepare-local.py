from pathlib import Path
import difflib,json,shutil
p=Path(__file__).resolve().parent;origin=p.parent/'packed-task-counts-20261125'
shutil.copytree(origin/'source-preview',p/'source-preview',dirs_exist_ok=True)
f=p/'source-preview/python/mirage/mpk/persistent_kernel.py';s=f.read_text();a='if raw not in ("0","1","2","3"):raise ValueError("Invalid packed_task_counts_mask")';assert s.count(a)==1;s=s.replace(a,'if raw not in ("0","1","2","3","4"):raise ValueError("Invalid packed_task_counts_mask")');f.write_text(s)
f=p/'source-preview/include/mirage/persistent_kernel/runtime_header.h';s=f.read_text();a='MPK_PACKED_TASK_COUNTS_MASK>3';assert s.count(a)==1;s=s.replace(a,'MPK_PACKED_TASK_COUNTS_MASK>4');f.write_text(s)
s=(origin/'preflight-build.py').read_text();s=s.replace("[('control',0),('dependency',1),('trigger',2),('both',3)]", "[('control',0),('dependency',1),('encoding',4)]");assert "('encoding',4)" in s;(p/'preflight-build.py').write_text(s)
s=(origin/'check-controls.py').read_text().replace('for mask in range(4):','for mask in range(5):').replace('packed_task_counts_mask=(mask+1)%4','packed_task_counts_mask=(mask+1)%5').replace("for raw in ['-1','4','01','yes']:","for raw in ['-1','5','01','yes']:");(p/'check-controls.py').write_text(s)
s=(origin/'prepare-source-audit.py').read_text().replace("parent=p.parent/'trigger-metadata-20261125-34'", "parent=p.parent/'packed-task-counts-20261125-39'")
s=s.replace("manifest=json.loads((parent/'source-sha256.json').read_text())['source']", "manifest=json.loads((parent/'prepared-source-sha256.json').read_text())['source']")
s=s.replace("['include/mirage/persistent_kernel/persistent_kernel.cuh','include/mirage/persistent_kernel/runtime_header.h','python/mirage/mpk/persistent_kernel.py']", "['include/mirage/persistent_kernel/runtime_header.h','python/mirage/mpk/persistent_kernel.py']")
(p/'prepare-source-audit.py').write_text(s)
(p/'experiment-plan.json').write_text(json.dumps(dict(scope='Same workload and graph as39. CPU-only preparation for an encoding control; no GPU launch yet.',cases={'0':'Original descriptor and lookups','1':'Existing cached dependency count','4':'Same packed descriptor representation as1, with original global dependency/trigger count lookups'},purpose='Separate packed representation from removing immutable-count lookups; do not attribute a net benefit to caching from a layout-changing comparison alone.',invariants=['All tensor task sources and tiling','FIFO mapping/order','Release/acquire atomics and NVSHMEM','128-byte descriptor size and field offsets','No extra GPU allocation'],priority='Complete39and any positive41replication first; no concurrent GPU study.'),indent=2)+'\n')
print('Prepared encoding-only mode4; actual39source untouched')

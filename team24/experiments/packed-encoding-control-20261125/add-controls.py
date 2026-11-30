from pathlib import Path
import os,sys
p=Path(sys.argv[1])
for n,a,b in [('python/mirage/mpk/persistent_kernel.py','if raw not in ("0","1","2","3"):raise ValueError("Invalid packed_task_counts_mask")','if raw not in ("0","1","2","3","4"):raise ValueError("Invalid packed_task_counts_mask")'),('include/mirage/persistent_kernel/runtime_header.h','MPK_PACKED_TASK_COUNTS_MASK>3','MPK_PACKED_TASK_COUNTS_MASK>4')]:
 f=p/n;s=f.read_text();assert s.count(a)==1;s=s.replace(a,b);tmp=f.with_name(f.name+'.tmp');tmp.write_text(s);os.replace(tmp,f)
print('Enabledencoding-onlymode4; noexistingmodechanged')

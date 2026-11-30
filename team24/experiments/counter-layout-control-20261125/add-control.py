from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def save(p,s):
 t=p.with_name(p.name+'.reserved-tmp');t.write_text(s);os.replace(t,p)
f=root/'include/mirage/persistent_kernel/counter_layout.h';s=f.read_text();assert s.count('MPK_COUNTER_LAYOUT>3')==1;s=s.replace('MPK_COUNTER_LAYOUT>3','MPK_COUNTER_LAYOUT>4');assert s.count('#elif MPK_COUNTER_LAYOUT==3\n return logical_count*16;')==1;s=s.replace('#elif MPK_COUNTER_LAYOUT==3\n return logical_count*16;','#elif MPK_COUNTER_LAYOUT==3 || MPK_COUNTER_LAYOUT==4\n return logical_count*16;');save(f,s)
f=root/'python/mirage/mpk/persistent_kernel.py';s=f.read_text();a='("0","1","2","3"):raise ValueError("Invalid counter_layout_mode")';assert s.count(a)==1;s=s.replace(a,'("0","1","2","3","4"):raise ValueError("Invalid counter_layout_mode")');save(f,s)
print('Added reservation-only control using atomicfile replacements',root)

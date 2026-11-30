"""Inspect actual outlined scheduler parameter access; not a latency attribution."""
from pathlib import Path
from collections import Counter
import json,re,subprocess,sys
p=Path(sys.argv[1]);lib=p/'preflight/scheduler/preflight.so';tool='/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/bin/cuobjdump';proc=subprocess.Popen([tool,'--dump-sass',str(lib)],stdout=subprocess.PIPE,text=True);active=False;ins=[];counts=Counter()
for line in proc.stdout:
 if 'Function :' in line:active='execute_scheduler' in line and 'persistent_kernel' not in line
 if not active:continue
 m=re.match(r'\s*/\*[0-9a-fA-F]+\*/\s*(.*?)\s*/\* 0x',line)
 if not m:continue
 text=re.sub(r'\s+',' ',m.group(1)).strip();ins.append(text)
 for op in ['LDL','STL','LDC','ULDC','LDG','CALL']:
  if re.search(r'\b'+op+r'(?:\.|\s)',text):counts[op]+=1
assert proc.wait()==0 and ins
j=dict(instructions=len(ins),static_opcode_counts=dict(counts),first_instructions=ins[:55],local_load_examples=[x for x in ins if re.search(r'\bLDL(?:\.|\s)',x)][:25],limits='Static function instructions include all paths. Local loads can include argument access, local arrays or spills; counts alone do not identify executed cost or explain the measured regression.')
(p/'scheduler-argument-audit.json').write_text(json.dumps(j,indent=2)+'\n');print(json.dumps(j,indent=2))

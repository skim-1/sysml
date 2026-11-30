"""Static persistent-entry opcode counts; not executed traffic or causal evidence."""
from pathlib import Path
from collections import Counter
import json,re,subprocess,sys
p=Path(sys.argv[1]);tool='/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/bin/cuobjdump';rows=[]
for name in ['compile-parent','compile-control','compile-hoist','compile-atomic','compile-store','compile-readonly']:
 lib=next((p/name/'compiled').glob('mpk_launcher_rank0*.so'))
 proc=subprocess.Popen([tool,'--dump-sass',str(lib)],stdout=subprocess.PIPE,text=True);active=False;counts=Counter();examples={}
 for line in proc.stdout:
  if 'Function :' in line:active='persistent_kernel' in line
  if not active:continue
  m=re.match(r'\s*/\*[0-9a-fA-F]+\*/\s*(.*?)\s*/\* 0x',line)
  if not m:continue
  ins=re.sub(r'\s+',' ',m.group(1)).strip();op=re.search(r'\b(?:ATOMG|ATOM|REDG|RED|LDG|STG|MEMBAR)[A-Z0-9_.]*\b',ins)
  if op:
   key=op[0];counts[key]+=1;examples.setdefault(key,ins)
 assert proc.wait()==0
 rows.append(dict(case=name,static_opcode_counts=dict(counts),example_instructions=examples))
(p/'counter-instruction-audit.json').write_text(json.dumps(dict(rows=rows,limits='Static sites, not dynamic executions, signaling visibility or proof of a latency cause. Different source branches can change instruction selection and register lifetimes.'),indent=2)+'\n');print(json.dumps(rows,indent=2))

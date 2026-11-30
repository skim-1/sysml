"""Inspect actual generated entry; collapse byte-equivalent candidate streams."""
from pathlib import Path
from collections import Counter
import hashlib,json,re,subprocess,sys
p=Path(sys.argv[1]);tool='/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/bin/cuobjdump';rows=[];seen={};eligible=[]
for name,mask in [('control',0),('lender',1),('scheduler',2),('both',3),('previous-static-entry',0)]:
 lib=p/'preflight'/name/'preflight.so';assert lib.exists()
 proc=subprocess.Popen([tool,'--dump-sass',str(lib)],stdout=subprocess.PIPE,text=True);active=False;instructions=[];ops=Counter()
 for line in proc.stdout:
  if 'Function :' in line:active='persistent_kernel' in line
  if not active:continue
  m=re.match(r'\s*/\*[0-9a-fA-F]+\*/\s*(.*?)\s*/\* 0x',line)
  if not m:continue
  ins=re.sub(r'\s+',' ',m.group(1)).strip();instructions.append(ins)
  op=re.search(r'\b(?:ATOMG|ATOM|ATOMS|REDG|RED|LDG|STG|MEMBAR)[A-Z0-9_.]*\b',ins)
  if op:ops[op[0]]+=1
 assert proc.wait()==0 and instructions
 digest=hashlib.sha256('\n'.join(instructions).encode()).hexdigest();equivalent=seen.get(digest)
 row=dict(case=name,mask=mask,instructions=len(instructions),normalized_instruction_sha256=digest,static_opcode_counts=dict(ops),same_stream_as=equivalent)
 rows.append(row)
 if equivalent is None:
  seen[digest]=name
  if mask:eligible.append(dict(name=name,mask=mask))
(p/'preflight-code-audit.json').write_text(json.dumps(dict(rows=rows,eligible_candidates=eligible,rule='Keep distinct generated instruction streams only; no timing data used to filter. Static counts are not executed work or proof of speedup.'),indent=2)+'\n')
print(json.dumps(rows,indent=2));print('DISTINCT_GPU_CANDIDATES',eligible)

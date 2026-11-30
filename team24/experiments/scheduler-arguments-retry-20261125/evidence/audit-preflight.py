"""Audit entry AND outlined scheduler code, before consulting GPU timings."""
from pathlib import Path
from collections import Counter
import hashlib,json,re,subprocess,sys
p=Path(sys.argv[1]);tool='/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/bin/cuobjdump'
rows=[];seen={};eligible=[]
for name,mode in [('control',0),('value',1),('reference',2),('gridreference',3)]:
 lib=p/'preflight'/name/'preflight.so';assert lib.exists()
 proc=subprocess.Popen([tool,'--dump-sass',str(lib)],stdout=subprocess.PIPE,text=True)
 functions={};active=None
 for line in proc.stdout:
  if 'Function :' in line:
   symbol=line.split('Function :',1)[1].strip()
   active=symbol if 'persistent_kernel' in symbol or 'execute_scheduler' in symbol else None
   if active is not None:functions[active]=[]
  if active is None:continue
  m=re.match(r'\s*/\*[0-9a-fA-F]+\*/\s*(.*?)\s*/\* 0x',line)
  if m:functions[active].append(re.sub(r'\s+',' ',m.group(1)).strip())
 assert proc.wait()==0 and any('persistent_kernel' in k and v for k,v in functions.items())
 if mode:assert any('execute_scheduler' in k and v for k,v in functions.items())
 audited=[]
 for symbol,ins in sorted(functions.items()):
  counts=Counter()
  for instruction in ins:
   for op in ['LDL','STL','LDC','ULDC','LDG','STG','CALL']:
    if re.search(r'\b'+op+r'(?:\.|\s)',instruction):counts[op]+=1
  audited.append(dict(symbol=symbol,instructions=len(ins),normalized_instruction_sha256=hashlib.sha256('\n'.join(ins).encode()).hexdigest(),static_opcode_counts=dict(counts),local_load_examples=[x for x in ins if re.search(r'\bLDL(?:\.|\s)',x)][:12]))
 streams=sorted(('entry' if 'persistent_kernel' in r['symbol'] else 'scheduler',r['normalized_instruction_sha256']) for r in audited)
 digest=hashlib.sha256(json.dumps(streams).encode()).hexdigest();equivalent=seen.get(digest)
 resource=(p/'preflight'/name/'resources.txt').read_text().splitlines()
 resources=[dict(symbol=line.strip(),usage=resource[i+1].strip()) for i,line in enumerate(resource[:-1]) if 'Function' in line and ('persistent_kernel' in line or 'execute_scheduler' in line)]
 rows.append(dict(case=name,mask=mode,functions=audited,resources=resources,combined_instruction_sha256=digest,same_stream_as=equivalent,diagnostic_only=mode==1))
 if equivalent is None:
  seen[digest]=name
  if mode>=2:eligible.append(dict(name=('argreference' if name=='reference' else name),mask=mode))
(p/'preflight-code-audit.json').write_text(json.dumps(dict(rows=rows,eligible_candidates=eligible,rule='Hash entry and outlined scheduler streams. Value mode is a CPU-only diagnostic already tested in study42. Keep distinct reference variants; no GPU timings used. Static counts do not prove executed cost or speedup.'),indent=2)+'\n')
for row in rows:print(row['case'],row['same_stream_as'],[(r['instructions'],r['static_opcode_counts']) for r in row['functions']],flush=True)
print('DISTINCT_GPU_CANDIDATES',eligible)

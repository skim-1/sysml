"""Audit entry AND outlined scheduler code, before consulting GPU timings."""
from pathlib import Path
from collections import Counter
import hashlib,json,re,subprocess,sys
p=Path(sys.argv[1]);tool='/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/bin/cuobjdump'
rows=[];seen={};eligible=[]
for name,mode in [('control',0),('ordinary',1),('both',2)]:
 lib=p/'preflight'/name/'preflight.so';assert lib.exists()
 proc=subprocess.Popen([tool,'--dump-sass',str(lib)],stdout=subprocess.PIPE,text=True)
 functions={};active=None
 for line in proc.stdout:
  if 'Function :' in line:
   symbol=line.split('Function :',1)[1].strip()
   active=symbol if 'persistent_kernel' in symbol or 'prepare_kernel' in symbol else None
   if active is not None:functions[active]=[]
  if active is None:continue
  m=re.match(r'\s*/\*[0-9a-fA-F]+\*/\s*(.*?)\s*/\* 0x',line)
  if m:functions[active].append(re.sub(r'\s+',' ',m.group(1)).strip())
 assert proc.wait()==0 and any('persistent_kernel' in k and v for k,v in functions.items())
 if mode:assert any('prepare_kernel' in k and v for k,v in functions.items())
 audited=[]
 for symbol,ins in sorted(functions.items()):
  counts=Counter()
  for instruction in ins:
   for op in ['LDL','STL','LDC','ULDC','LDG','LD','STG','ATOM','RED','CCTL','CALL']:
    if re.search(r'\b'+op+r'(?:\.|\s)',instruction):counts[op]+=1
  audited.append(dict(symbol=symbol,instructions=len(ins),normalized_instruction_sha256=hashlib.sha256('\n'.join(ins).encode()).hexdigest(),static_opcode_counts=dict(counts),atomic_examples=[x for x in ins if re.search(r'\b(?:ATOM|RED)(?:\.|\s)',x)],load_contexts=[dict(index=i,context=ins[max(0,i-2):i+10]) for i,x in enumerate(ins) if 'LD.E.64.STRONG.SYS' in x],acquire_examples=[x for x in ins if 'STRONG.SYS' in x and re.search(r'\b(?:LD|LDG)(?:\.|\s)',x)],local_load_examples=[x for x in ins if re.search(r'\bLDL(?:\.|\s)',x)][:12]))
 streams=sorted(('entry' if 'persistent_kernel' in r['symbol'] else 'prepare',r['normalized_instruction_sha256']) for r in audited)
 digest=hashlib.sha256(json.dumps(streams).encode()).hexdigest();equivalent=seen.get(digest)
 resource=(p/'preflight'/name/'resources.txt').read_text().splitlines()
 resources=[dict(symbol=line.strip(),usage=resource[i+1].strip()) for i,line in enumerate(resource[:-1]) if 'Function' in line and ('persistent_kernel' in line or 'prepare_kernel' in line)]
 rows.append(dict(case=name,mask=mode,functions=audited,resources=resources,combined_instruction_sha256=digest,same_stream_as=equivalent,diagnostic_only=False))
 if equivalent is None:
  seen[digest]=name
  if mode:eligible.append(dict(name=name,mask=mode))
(p/'preflight-code-audit.json').write_text(json.dumps(dict(rows=rows,eligible_candidates=eligible,rule='Hash persistent entry plus initialization kernel. Keep distinct generated deferred-acquire variants before timings; static counts are not executed work or speedup proof.'),indent=2)+'\n')
for row in rows:print(row['case'],row['same_stream_as'],[(r['instructions'],r['static_opcode_counts']) for r in row['functions']],flush=True)
print('DISTINCT_GPU_CANDIDATES',eligible)

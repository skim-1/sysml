"""Compare static persistent-kernel instruction streams, not executed work."""
from pathlib import Path
import hashlib,json,re,subprocess,sys
streams={}
p=Path(sys.argv[1]);tool='/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/bin/cuobjdump';rows=[]
for name in ['compile-reference','compile-bestzero','compile-identity','compile-prune','compile-prefetch4','compile-prefetch8','compile-prefetch20']:
 libs=list((p/name/'compiled').glob('mpk_launcher_rank0*.so'))
 if not libs:continue
 proc=subprocess.Popen([tool,'--dump-sass',str(libs[0])],stdout=subprocess.PIPE,text=True)
 active=False;instructions=[]
 for line in proc.stdout:
  if 'Function :' in line:active='persistent_kernel' in line
  if not active:continue
  m=re.match(r'\s*/\*[0-9a-fA-F]+\*/\s*(.*?)\s*/\* 0x',line)
  if m:instructions.append(re.sub(r'\s+',' ',m.group(1)).strip())
 assert proc.wait()==0 and instructions,name
 streams[name]=instructions
 rows.append(dict(case=name,instructions=len(instructions),normalized_static_instruction_sha256=hashlib.sha256('\n'.join(instructions).encode()).hexdigest()))
result=dict(rows=rows,limits='Static instructions include dormant paths; equal streams do not prove identical runtime addresses, placement, dynamic traffic or execution time.')
if 'compile-bestzero' in streams and 'compile-identity' in streams:
 a,b=streams['compile-bestzero'],streams['compile-identity'];changes=[]
 old_source=(p.parent/'zero-split-confirmation-20261123-28/source/include/mirage/persistent_kernel/persistent_kernel.cuh').read_text().splitlines()
 new_source=(p/'source/include/mirage/persistent_kernel/persistent_kernel.cuh').read_text().splitlines()
 for i,(x,y) in enumerate(zip(a,b)):
  if x==y:continue
  mx=re.fullmatch(r'IMAD.MOV.U32 R8, RZ, RZ, (0x[0-9a-f]+) ;',x)
  my=re.fullmatch(r'IMAD.MOV.U32 R8, RZ, RZ, (0x[0-9a-f]+) ;',y)
  info=dict(instruction_index=i,old=x,new=y,assert_source_line_change=False)
  if mx and my:
   oldline,newline=int(mx[1],16),int(my[1],16)
   if 0<oldline<=len(old_source) and 0<newline<=len(new_source):
    srcold,srcnew=old_source[oldline-1].strip(),new_source[newline-1].strip()
    info.update(old_source_line=oldline,new_source_line=newline,old_source=srcold,new_source=srcnew,
       assert_source_line_change=srcold==srcnew and 'assert(' in srcold)
  changes.append(info)
 result['rebuild_control_comparison']=dict(instructions_same_length=len(a)==len(b),differences=changes,
     only_assert_source_line_immediates_changed=len(a)==len(b) and all(r['assert_source_line_change'] for r in changes))
(p/'static-sass-comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

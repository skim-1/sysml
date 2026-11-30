"""Compile-only instruction inspection; never a GPU timing result."""
from pathlib import Path
import json,subprocess,re,sys
p=Path(sys.argv[1]);rows=[]
for name in ['control','both']:
 folder=p/'ptx-audit'/name;folder.mkdir(parents=True,exist_ok=True)
 args=json.loads((p/'preflight'/name/'command.json').read_text());idx=args.index('-o');args[idx+1]=str(folder/'inspection.so')
 args.extend(['--keep','--keep-dir',str(folder)])
 (folder/'command.json').write_text(json.dumps(args,indent=2)+'\n')
 print('PTX_AUDIT_START',name,flush=True)
 with (folder/'compile.log').open('w') as f:subprocess.run(args,check=True,stdout=f,stderr=subprocess.STDOUT)
 ptx=list(folder.glob('*.ptx'));assert ptx,(name,'no retained PTX')
 entry=[]
 for f in ptx:
  lines=f.read_text().splitlines();active=False;depth=0;started=False
  for line in lines:
   if '.entry _Z17persistent_kernel' in line:active=True
   if not active:continue
   entry.append(line)
   depth+=line.count('{')-line.count('}')
   if '{' in line:started=True
   if started and depth==0:active=False;break
 assert entry,'persistent-kernel PTX not found'
 text='\n'.join(entry)
 row=dict(case=name,ptx_files=[str(f) for f in ptx],persistent_rem_u64=len(re.findall(r'\brem\.u64\b',text)),persistent_div_u64=len(re.findall(r'\bdiv\.u64\b',text)))
 rows.append(row);print('PTX_AUDIT_DONE',row,flush=True)
(p/'ptx-audit.json').write_text(json.dumps(dict(rows=rows,limits='Static PTX counts are not executed instruction counts or speedup evidence. Other runtime divisions remain.'),indent=2)+'\n')

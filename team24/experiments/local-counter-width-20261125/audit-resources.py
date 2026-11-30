"""Read compiled resources and static SASS; no GPU execution required."""
from pathlib import Path
import json,re,subprocess,sys
root=Path(sys.argv[1]);tool='/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/bin/cuobjdump';rows=[]
for folder in sorted(root.glob('compile-*')):
    libraries=list((folder/'compiled').glob('mpk_launcher_rank0*.so'))
    if not libraries:continue
    lib=libraries[0]
    output=subprocess.check_output([tool,'--dump-resource-usage',str(lib)],text=True)
    (folder/'compiler-resources.txt').write_text(output);resource=None
    lines=output.splitlines()
    for i,line in enumerate(lines):
        if 'Function' in line and 'persistent_kernel' in line:resource=lines[i+1].strip()
    p=subprocess.Popen([tool,'--dump-sass',str(lib)],stdout=subprocess.PIPE,text=True)
    active=False;count=0;last=-1;ops={}
    for line in p.stdout:
        if 'Function :' in line:active='persistent_kernel' in line
        if not active:continue
        address=re.match(r'\s*/\*([0-9a-fA-F]+)\*/',line)
        if not address:continue
        last=max(last,int(address.group(1),16));count+=1
        for op in ['LDL','STL','CALL']:
            if re.search(r'\b'+op+r'(?:\.|\s)',line):ops[op]=ops.get(op,0)+1
    assert p.wait()==0
    row=dict(case=folder.name,persistent_kernel_resources=resource,static_instruction_count=count,
             approximate_text_bytes=last+16,static_opcode_counts=ops)
    rows.append(row);print(json.dumps(row),flush=True)
(root/'compiler-resource-audit.json').write_text(json.dumps(rows,indent=2)+'\n')

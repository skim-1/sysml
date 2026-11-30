"""Compile cached rank-zero CUDA source without initializing a GPU/model.
This is compile/resource inspection, never a substitute for GPU validation.
"""
from pathlib import Path
import ast,hashlib,json,subprocess,sys
p=Path(sys.argv[1]);old=p.parent/'fifo-identity-20261123-26/compile-split'
source=p/'source';out=p/'preflight';out.mkdir(exist_ok=True)
command=next(ast.literal_eval(line) for line in (old/'run.log').read_text().splitlines() if line.startswith("['") and '/nvcc' in line)
tree=ast.parse((source/'python/mirage/mpk/persistent_kernel.py').read_text())
hard=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='HARD_CODE' for t in n.targets))
cuda=(old/'compiled/test_rank0.cu').read_text();marker='\n#include <Python.h>\n';assert cuda.count(marker)==1
cuda=cuda[:cuda.index(marker)]+hard
path=out/'test.cu';path.write_text(cuda)
records=[]
for name,outline_mask in [('control',0),('lender',1),('scheduler',2),('both',3),('previous-static-entry',0)]:
    store=0;metadata_mode=0
    folder=out/name;folder.mkdir(exist_ok=True);lib=folder/'preflight.so'
    args=[]
    for i,arg in enumerate(command):
        if i==1:arg=str(path)
        elif i>0 and command[i-1]=='-o':arg=str(lib)
        elif arg=='-arch=native':arg='-arch=sm_80'
        else:arg=arg.replace(str(old.parent/'source'),str(source))
        args.append(arg)
    args.append('-DMPK_RING_INDEX_MASK=0')
    args.append('-DMPK_TRIGGER_METADATA_MODE=0')
    args.append(f'-DMPK_ROLE_OUTLINE_MASK={outline_mask}')
    if name=='previous-static-entry':args.append('-DMPK_ZERO_STATIC_ENTRY')
    if store:args.append('-DMPK_SINGLE_PRODUCER_STORE')
    assert f'-I{source}/include' in args
    assert not any(str(old.parent/'source') in a for a in args), 'prior source include leaked into preflight'
    (folder/'command.json').write_text(json.dumps(args,indent=2)+'\n')
    print('PREFLIGHT_START',name,flush=True)
    with (folder/'compile.log').open('w') as log:subprocess.run(args,check=True,stdout=log,stderr=subprocess.STDOUT)
    tool='/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/bin/cuobjdump'
    usage=subprocess.check_output([tool,'--dump-resource-usage',str(lib)],text=True)
    (folder/'resources.txt').write_text(usage)
    records.append(dict(case=name,trigger_metadata_mode=metadata_mode,role_outline_mask=outline_mask,single_store=store,library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),compile_passed=True))
    print('PREFLIGHT_DONE',name,flush=True)
(out/'validation.json').write_text(json.dumps(records,indent=2)+'\n')

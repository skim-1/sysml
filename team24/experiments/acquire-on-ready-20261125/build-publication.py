from pathlib import Path
import hashlib,json,subprocess,sys
p=Path(sys.argv[1]);args=['/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/bin/nvcc','-std=c++17','-arch=sm_80','-O3','-I'+str(p/'source/include'),str(p/'check-publication.cu'),'-o',str(p/'check-publication')]
with(p/'publication-compile.log').open('w') as out:subprocess.run(args,check=True,stdout=out,stderr=subprocess.STDOUT)
files=['check-publication.cu','check-publication','source/include/mirage/persistent_kernel/mpk_atoms.cuh']
(p/'publication-build.json').write_text(json.dumps(dict(command=args,compile_passed=True,sha256={n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in files}),indent=2)+'\n')
print('Publication diagnostic compiled')

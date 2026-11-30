"""Compile actual generated tensor source with the new runtime, without a GPU.
This is a CUDA syntax/code-generation check, not a runnable numerical test.
"""
from pathlib import Path
import ast,json,subprocess,sys
root=Path(sys.argv[1]);prior=root.parent/'dynamic-unified-20261123-24'
lines=(prior/'compile-unified104/run.log').read_text().splitlines()
command=ast.literal_eval(next(line for line in lines if line.startswith("['") and '/bin/nvcc' in line))
command=[arg.replace(str(prior/'source'),str(root/'source')) for arg in command]
command[1]=str(prior/'compile-unified104/kernel_0.cu')
command[command.index('-o')+1]=str(root/'cpu-preflight.o')
command=[arg.replace('-arch=native','-arch=sm_80') for arg in command if arg!='-shared']
command+=['-c','-DMPK_LEND_CHUNK_ROWS=16']
(root/'cpu-preflight-command.json').write_text(json.dumps(command,indent=2)+'\n')
with (root/'cpu-preflight.log').open('w') as stream:
    result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
(root/'cpu-preflight-result.json').write_text(json.dumps(dict(exit_code=result.returncode,
    scope='Generated rank-0 task source, new runtime, 16-row chunks, A100 sm_80 target, compile-only on login CPU; no GPU execution/device-link/numerical validation'),indent=2)+'\n')
sys.exit(result.returncode)

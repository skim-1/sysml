import pathlib,os,shutil,subprocess,tarfile,json,hashlib
base=pathlib.Path(os.environ['PSCRATCH'])/'team24-mpk';run=base/'runs/multigpu-20261108-01'
snapshot=run/'source-snapshot';snapshot.mkdir(exist_ok=True)
files=['demo/qwen3/demo.py','demo/qwen3/assigned_sm_adapter.py','include/mirage/persistent_kernel/persistent_kernel.cuh','include/mirage/persistent_kernel/assigned_sm_hooks.cuh','python/mirage/mpk/persistent_kernel.py']
delta=[]
for rel in files:
 dest=snapshot/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(run/'source'/rel,dest)
 d=subprocess.run(['diff','-u','--label','a/'+rel,'--label','b/'+rel,str(base/'mirage'/rel),str(run/'source'/rel)],capture_output=True)
 assert d.returncode in (0,1);delta.append(d.stdout.decode())
(run/'multigpu-adaptation.patch').write_text(''.join(delta))
for name in ['prepare.py','fix-sharded-tiles.py','activate-multigpu.sh','nvshmem-smoke.cu','run-on-node.sh','run-matrix.sh','run-one-gpu-control.sh','summarize-multigpu.py','analyze-control-phases.py','package-evidence.py']:
 shutil.copy2(base/name,run/name)
# Build a compressed evidence package. Keep generated code/graphs and traces,
# omit reproducible launcher binaries. Preserve the initial failed compile log.
archive=base/'runs/multigpu-20261108-01-evidence.tar.gz';manifest=[]
with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
 for p in sorted(run.rglob('*')):
  if not p.is_file() or p.is_symlink():continue
  rel=p.relative_to(run)
  if rel.parts[0]=='source' or p.suffix=='.so':continue
  if p.name=='sha256-manifest.json':continue
  tar.add(p,arcname=str(pathlib.Path(run.name)/rel),recursive=False)
  manifest.append({'path':str(rel),'bytes':p.stat().st_size})
(run/'evidence-files.json').write_text(json.dumps(manifest,indent=2)+'\n')
sha=hashlib.sha256()
with archive.open('rb') as f:
 for b in iter(lambda:f.read(8*1024*1024),b''):sha.update(b)
(run/'archive-sha256.txt').write_text(sha.hexdigest()+'  '+archive.name+'\n')
print(archive,archive.stat().st_size,sha.hexdigest(),flush=True)

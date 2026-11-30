"""Freeze exact source, drivers, libraries and profiler report identities."""
from pathlib import Path
import hashlib,json,subprocess,sys,tarfile
p=Path(sys.argv[1]);prior=p.parent/'zero-split-confirmation-20261123-28'
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
files=list(json.loads((prior/'source-sha256.json').read_text())['source'])+['include/mirage/persistent_kernel/queue_ring_index.h','include/mirage/persistent_kernel/single_store_proof.h']
out=dict(source={name:digest(p/'source'/name) for name in files},drivers={},libraries=[],raw_assigned_profiler_csv=[],nsight_reports=[])
if (p/'prepared-source-sha256.json').exists():
 assert out['source']==json.loads((p/'prepared-source-sha256.json').read_text())['source'],'Prepared source changed during experiment'
profiler=p.parents[1]/'sm-profiler'
out['assigned_profiler_commit']=subprocess.check_output(['git','-C',str(profiler),'rev-parse','HEAD'],text=True).strip()
out['assigned_profiler_git_status']=subprocess.check_output(['git','-C',str(profiler),'status','--porcelain'],text=True)
assert out['assigned_profiler_commit']=='71fb1c1629ded75ada34422951f264aa2f3a0832' and not out['assigned_profiler_git_status']
for name in ['executed-driver.sh','run-study.sh','execution-context.json','experiment-plan.json','replication-plan.json','confirmation-driver.sh','confirmation-restart.md','profile-driver.sh','run-followup.sh','run-allocation.sh']:
 if not (p/name).exists():continue
 out['drivers'][name]=digest(p/name)
assert out['drivers']['executed-driver.sh']==out['drivers']['run-study.sh'],'Executed driver was changed'
for folder in sorted(p.iterdir()):
 if not folder.is_dir() or not(folder/'output.json').exists():continue
 assert (folder/'exit-code.txt').read_text().strip()=='0',folder
 for lib in sorted((folder/'compiled').glob('mpk_launcher_rank*.so')):
  out['libraries'].append(dict(case=folder.name,path=str(lib.resolve()),sha256=digest(lib)))
 for key,pattern in [('raw_assigned_profiler_csv','assigned.rank*.trial-00.csv'),('nsight_reports','nsight.rank*.nsys-rep')]:
  for path in sorted(folder.glob(pattern)):out[key].append(dict(path=str(path),bytes=path.stat().st_size,sha256=digest(path)))
out['publication_test']={name:digest(p/name) for name in ['check-publication.cu','check-publication','publication-build.json','publication-validation.json'] if(p/name).exists()}
with tarfile.open(p/'executed-source-overlay.tar.gz','w:gz') as archive:
 for name in files:archive.add(p/'source'/name,arcname=name)
(p/'source-sha256.json').write_text(json.dumps(out,indent=2)+'\n')
print('Frozen source, executed drivers, profiler revision,',len(out['libraries']),'library hashes,',len(out['raw_assigned_profiler_csv']),'SM traces,',len(out['nsight_reports']),'Nsight reports')

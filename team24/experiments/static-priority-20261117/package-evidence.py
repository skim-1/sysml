from pathlib import Path
import tarfile,hashlib,json,sys
root=Path(sys.argv[1]);files=[]
for p in root.iterdir():
 if p.is_file() and p.suffix in ['.json','.txt','.py','.sh','.log','.gz'] and p.name!='static-priority-evidence.tar.gz':files.append(p)
for name in ['compile-fifo','compile-static_control','compile-static_critical',*[p.name for p in root.glob('repeat-*')], 'profile-fifo','profile-static_control','profile-static_critical']:
 folder=root/name
 if not folder.exists():continue
 for p in folder.iterdir():
  if p.is_file() and (p.name in ['run.log','output.json','exit-code.txt'] or p.name.endswith('.trials.json') or p.name.endswith('.validation.json')):files.append(p)
 if (folder/'compiled').exists():files.extend(p for p in (folder/'compiled').iterdir() if p.is_file())
if (root/'profile-analysis').exists():files.extend(p for p in (root/'profile-analysis').iterdir() if p.is_file())
raw_hash={}
for p in sorted(root.glob('profile-*/assigned*.csv')):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 raw_hash[str(p.relative_to(root))]=h.hexdigest()
manifest=root/'raw-trace-sha256.json';manifest.write_text(json.dumps(raw_hash,indent=2)+'\n');files.append(manifest)
archive=root/'static-priority-evidence.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
 for p in sorted(set(files)):tar.add(p,arcname=str(p.relative_to(root)))
h=hashlib.sha256(archive.read_bytes()).hexdigest();(root/'evidence-sha256.txt').write_text(h+'  '+archive.name+'\n')
print('PACKAGED',archive.stat().st_size,h,flush=True)

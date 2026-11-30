from pathlib import Path
import hashlib,json,subprocess,sys,tarfile
p=Path(sys.argv[1]);prior=p.parent/'chunked-lending-20261123-25'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
files=list(json.loads((prior/'source-sha256.json').read_text())['source'])
out=dict(source={name:digest(p/'source'/name) for name in files})
profiler=p.parents[1]/'sm-profiler'
out['assigned_profiler_commit']=subprocess.check_output(['git','-C',str(profiler),'rev-parse','HEAD'],text=True).strip()
out['assigned_profiler_git_status']=subprocess.check_output(['git','-C',str(profiler),'status','--porcelain'],text=True)
assert out['assigned_profiler_commit']=='71fb1c1629ded75ada34422951f264aa2f3a0832' and not out['assigned_profiler_git_status']
out['libraries']=[];out['raw_assigned_profiler_csv']=[]
for folder in sorted(p.iterdir()):
    if not folder.is_dir() or not(folder/'output.json').exists():continue
    for lib in sorted((folder/'compiled').glob('mpk_launcher_rank*.so')):
        out['libraries'].append(dict(case=folder.name,path=str(lib.resolve()),sha256=digest(lib)))
    for trace in sorted(folder.glob('assigned.rank*.trial-00.csv')):
        out['raw_assigned_profiler_csv'].append(dict(path=str(trace),bytes=trace.stat().st_size,sha256=digest(trace)))
for name in ['submitted-script.sh','run-confirmation.sh','experiment-plan.json']:
    out[name+'_sha256']=digest(p/name)
with tarfile.open(p/'executed-source-overlay.tar.gz','w:gz') as archive:
    for name in files:archive.add(p/'source'/name,arcname=name)
(p/'source-sha256.json').write_text(json.dumps(out,indent=2)+'\n')
print('Frozen source overlay, profiler version,',len(out['libraries']),'library hashes and',len(out['raw_assigned_profiler_csv']),'trace hashes')

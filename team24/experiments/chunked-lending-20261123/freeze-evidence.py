"""Freeze source, generated tensor code, actual libraries and trace hashes."""
from pathlib import Path
import hashlib,json,subprocess,sys,tarfile
root=Path(sys.argv[1]);prior=root.parent/'dynamic-unified-20261123-24'
files=list(json.loads((prior/'source-sha256.json').read_text())['source'])
files.append('include/mirage/persistent_kernel/chunked_lending.cuh')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
out=dict(source={name:digest(root/'source'/name) for name in files})
profiler=root.parents[1]/'sm-profiler'
out['assigned_profiler_commit']=subprocess.check_output(['git','-C',str(profiler),'rev-parse','HEAD'],universal_newlines=True).strip()
out['assigned_profiler_git_status']=subprocess.check_output(['git','-C',str(profiler),'status','--porcelain'],universal_newlines=True)
assert out['assigned_profiler_commit']=='71fb1c1629ded75ada34422951f264aa2f3a0832' and not out['assigned_profiler_git_status']
out['libraries']=[];out['generated_tensor_sources']=[];out['raw_assigned_profiler_csv']=[]
for folder in sorted(root.iterdir()):
    if not folder.is_dir() or not(folder/'output.json').exists():continue
    for lib in sorted((folder/'compiled').glob('mpk_launcher_rank*.so')):
        out['libraries'].append(dict(case=folder.name,path=str(lib.resolve()),sha256=digest(lib)))
    for cuda in sorted(folder.glob('kernel_*.cu')):
        rank=int(cuda.stem.rsplit('_',1)[1]);old=prior/'compile-unified104'/cuda.name
        entry=dict(case=folder.name,path=str(cuda),sha256=digest(cuda))
        if folder.name.startswith('compile-chunk'):
            entry['matches_prior_generated_tensor_source']=digest(cuda)==digest(old)
            assert entry['matches_prior_generated_tensor_source'],(folder,cuda,'generated task code changed')
        out['generated_tensor_sources'].append(entry)
for trace in sorted(root.glob('profile-*/assigned.rank*.trial-00.csv')):
    out['raw_assigned_profiler_csv'].append(dict(path=str(trace),bytes=trace.stat().st_size,sha256=digest(trace)))
for name in ['submitted-script.sh','run-chunks.sh','experiment-plan.json']:
    out[name+'_sha256']=digest(root/name)
old=(prior/'source/include/mirage/persistent_kernel/persistent_kernel.cuh').read_text()
new=(root/'source/include/mirage/persistent_kernel/persistent_kernel.cuh').read_text()
start='void execute_worker(RuntimeConfig config';end='\n#ifdef MPK_HIERARCHICAL'
old_worker=old[old.index(start):old.index(end,old.index(start))]
new_worker=new[new.index(start):new.index(end,new.index(start))]
assert old_worker==new_worker
out['worker_body_unchanged_from_whole_pass_control']=True
with tarfile.open(root/'executed-source-overlay.tar.gz','w:gz') as archive:
    for name in files:archive.add(root/'source'/name,arcname=name)
(root/'source-sha256.json').write_text(json.dumps(out,indent=2)+'\n')
print('Saved',len(files),'source files;',len(out['libraries']),'library hashes;',len(out['raw_assigned_profiler_csv']),'raw trace hashes; worker body and generated task source unchanged.')

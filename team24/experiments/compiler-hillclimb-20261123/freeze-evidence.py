from pathlib import Path
import hashlib,json,sys,tarfile,subprocess
p=Path(sys.argv[1]);ref=p.parent/'scheduler-confirmation-20261122-16/compile-baseline/compiled'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
records=[];plans=[];traces=[]
for folder in sorted(p.iterdir()):
    if not folder.is_dir() or not(folder/'output.json').exists():continue
    compiled=folder/'compiled';manifest=compiled/'compiled-schedule.json'
    isprofile=folder.name.startswith('profile-')
    for r in range(4):
        lib=next(compiled.glob(f'mpk_launcher_rank{r}.*.so'))
        original=(json.loads(manifest.read_text())['original_compiled_directory'] if manifest.exists() else str(compiled if isprofile else ref))
        origin=next(Path(original).glob(f'mpk_launcher_rank{r}.*.so'))
        assert digest(lib)==digest(origin)
        records.append(dict(case=folder.name,rank=r,path=str(lib.resolve()),sha256=digest(lib),
                            fifo_binary_sha256=digest(origin),same_fifo_binary=True,
                            graph_sha256=digest(compiled/f'task_graph_rank{r}.json')))
    if manifest.exists():plans.append(manifest)
    for trace in folder.glob('assigned.rank*.trial-00.csv'):
        traces.append(dict(path=str(trace),bytes=trace.stat().st_size,sha256=digest(trace)))
with tarfile.open(p/'executed-plan-metadata.tar.gz','w:gz') as out:
    for folder in sorted(p.iterdir()):
        if not folder.is_dir() or not(folder/'output.json').exists():continue
        for f in (folder/'compiled').glob('*.json'):
            out.add(f,arcname=str(folder.name+'/compiled/'+f.name))
out=dict(libraries=records,raw_assigned_profiler_csv=traces,
         original_fifo_binary_used_without_recompilation=True,
         submitted_script_sha256=digest(p/'submitted-script.sh'),
         training_plans_archive_sha256=digest(p/'frozen-plans.tgz'),
         executed_plan_metadata_sha256=digest(p/'executed-plan-metadata.tar.gz'))
profiler=p.parents[1]/'sm-profiler'
out['assigned_profiler_commit']=subprocess.check_output(['git','-C',str(profiler),'rev-parse','HEAD'],text=True).strip()
out['assigned_profiler_git_status']=subprocess.check_output(['git','-C',str(profiler),'status','--porcelain'],text=True)
assert out['assigned_profiler_commit']=='71fb1c1629ded75ada34422951f264aa2f3a0832' and not out['assigned_profiler_git_status']
(p/'source-sha256.json').write_text(json.dumps(out,indent=2)+'\n')
print('Frozen',len(records),'FIFO library/graph identities and',len(traces),'raw trace hashes')

from pathlib import Path
import tarfile,hashlib,json,sys
root=Path(sys.argv[1]);archive=root/'scheduling-alternatives-evidence.tar.gz'
traces=sorted((root/'profiled-complete').glob('*/*.csv'))
assert len(traces)==32
with (root/'raw-trace-sha256.txt').open('w') as f:
 for path in traces:
  h=hashlib.sha256()
  with path.open('rb') as stream:
   for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
  f.write(h.hexdigest()+'  '+str(path.relative_to(root))+'\n')
assert (root/'assigned-profiler.diff').stat().st_size==0
manifest={'status':'completed comparisons; negative bitmap result; small resource changes',
'pilot_job':61437056,'pilot_job_status':'benchmark and repeat phases completed; profiling driver later failed',
'complete_diagnostic_job':61438150,'complete_diagnostic_status':'COMPLETED exit 0',
'listed_alternative_implemented':['producer-published LOCAL event-readiness bitmap'],
'static_precursor_experiments':['scheduler-block count sweep','static 100-worker/8-scheduler redistribution'],
'not_implemented':['cross-worker work stealing','new hierarchical cross-GPU scheduler','dynamic SM role switching'],
'raw_trace_files_bundled':False,'raw_trace_files':len(traces),
'raw_trace_location':str(root/'profiled-complete'),'raw_trace_checksums':'raw-trace-sha256.txt',
'generated_token_validation':'passed all reported measured trials and ranks','full_numerical_validation':False,
'assigned_profiler_library_modified':False}
(root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
folders=[p for p in root.iterdir() if p.is_dir() and (p.name.startswith(('1g-','4g-')) or p.name in ['source','repeats','resource-count-repeats','profiled','profiled-complete','phase-analysis-cache'])]
files=[p for p in root.iterdir() if p.is_file() and p!=archive and p.suffix in ['.py','.sh','.md','.json','.txt','.log','.png','.diff']]
for folder in folders:files.extend(p for p in folder.rglob('*') if p.is_file())
kept=[]
with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
 for path in sorted(set(files)):
  rel=path.relative_to(root)
  if '__pycache__' in rel.parts or path.suffix=='.pyc':continue
  if path.suffix=='.csv' or path.name.endswith('.so') or '.so.' in path.name:continue
  if path.name.startswith('assigned.') and not path.name.endswith('.validation.json'):continue
  tar.add(path,arcname=str(rel),recursive=False);kept.append(str(rel))
(root/'evidence-inventory.json').write_text(json.dumps(kept,indent=2)+'\n')
h=hashlib.sha256()
with archive.open('rb') as f:
 for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
(root/'evidence-sha256.txt').write_text(h.hexdigest()+'  '+archive.name+'\n')
print('PACKAGED_FILES',len(kept),'BYTES',archive.stat().st_size,'SHA256',h.hexdigest())

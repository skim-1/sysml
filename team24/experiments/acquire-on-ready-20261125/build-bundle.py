from pathlib import Path
import hashlib,json,zipfile,sys,datetime
p=Path(sys.argv[1]);manifest={}
for name in ['README.md','write-report.py','plot-timelines.py','holdout-summary.json','runtime-config-validation.json','source-sha256.json','profile-accounting.json','wait-causes-and-global-bounds.json','profile-ownership-validation.json','nsight-mechanism.json']:
 f=p/name
 if f.exists():manifest[name]=hashlib.sha256(f.read_bytes()).hexdigest()
(p/'report-inputs.json').write_text(json.dumps(dict(generated_at=datetime.datetime.now().astimezone().isoformat(),sha256=manifest),indent=2)+'\n')
archive=p/'evidence-bundle.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
 for f in sorted(p.rglob('*')):
  if not f.is_file():continue
  rel=f.relative_to(p)
  if any(n in rel.parts for n in ['__pycache__','source-preview']):continue
  if len(rel.parts)>1 and rel.parts[0] not in ['evidence','executed-source','preflight-records']:continue
  if len(rel.parts)==1 and f.suffix not in ['.md','.json','.csv','.png','.pdf','.py','.sh','.txt','.patch','.cpp','.h','.cu'] and f.name!='executed-source-overlay.tar.gz':continue
  z.write(f,rel.as_posix())
h=hashlib.sha256(archive.read_bytes()).hexdigest();(p/'evidence-bundle.sha256').write_text(h+'  evidence-bundle.zip\n')
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print('Validated ZIP:',archive,'bytes',archive.stat().st_size,'sha256',h)

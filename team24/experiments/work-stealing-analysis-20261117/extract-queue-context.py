"""Extract queue-load and scheduler-processing ranges from the original profiler archive."""
from pathlib import Path
import tarfile,re,csv,io,json,time
import numpy as np
P=Path(__file__).resolve().parent;S=P.parent/'trace-attribution-20261109';ARCH=P.parent/'multigpu-20261108/multigpu-20261108-01-evidence.tar.gz'
class TarReader(io.RawIOBase):
 def __init__(self,stream): self.stream=stream
 def readable(self): return True
 def readinto(self,b):
  data=self.stream.read(len(b));b[:len(data)]=data;return len(data)
tick=time.monotonic();found=[]
with tarfile.open(ARCH,'r|gz') as tar:
 for m in tar:
  hit=re.search(r'/long/profiled/assigned\.rank([0-3])\.trial-(0[0-4])\.csv$',m.name)
  if not hit:continue
  rank,trial=int(hit[1]),int(hit[2])+1;dest=P/f'queue-context-r{rank}-t{trial}.npz'
  if dest.exists():found.append(dest.name);continue
  q=[];scheduler=[]
  rows=csv.reader(io.TextIOWrapper(io.BufferedReader(TarReader(tar.extractfile(m)),buffer_size=1024*1024),encoding='utf8',newline=''));h=next(rows);d={k:h.index(k) for k in h}
  ai,ni,ki,bi,wi,loi,hii=(d[k] for k in ['actor','event_no','event_type','block_id','warp_group','start_ns','end_ns'])
  for row in rows:
   if row[ki]!='0':continue
   if row[ai]=='worker' and row[ni]=='1':q.append((int(row[loi]),int(row[hii]),int(row[bi])))
   elif row[ai]=='scheduler' and row[ni]=='6':scheduler.append((int(row[loi]),int(row[hii]),int(row[bi])*4+int(row[wi])))
  q=np.array(q,dtype=np.int64);scheduler=np.array(scheduler,dtype=np.int64)
  base=json.loads((S/f'4g-long-r{rank}-t{trial}.json').read_text())
  assert abs(int((q[:,1]-q[:,0]).sum())/96/1e6-base['queue_ms'])<1e-6
  assert abs(int((scheduler[:,1]-scheduler[:,0]).sum())/48/1e6-base['scheduler_processing_ms_per_warp'])<1e-6
  np.savez_compressed(dest,queue=q,scheduler=scheduler);found.append(dest.name)
  print('EXTRACTED',rank,trial,'queue_ranges',len(q),'scheduler_ranges',len(scheduler),'seconds',round(time.monotonic()-tick,1),flush=True)
assert len(found)==20,found
(P/'extraction-validation.json').write_text(json.dumps({'traces':len(found),'queue_phase_sums_reconcile':True,'scheduler_phase_sums_reconcile':True,'archive':str(ARCH)},indent=2)+'\n')

"""Kill only orphaned ranks of this exact experiment after mpirun exits."""
from pathlib import Path
import os,signal,sys,time
expected=os.fsencode(sys.argv[1]);killed=[]
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:
  if proc.stat().st_uid!=os.getuid():continue
  argv=(proc/'cmdline').read_bytes().split(b'\0')
  if len(argv)>1 and argv[1]==expected and Path(os.fsdecode(argv[0])).name.startswith('python'):
   os.kill(int(proc.name),signal.SIGKILL);killed.append(int(proc.name))
 except (FileNotFoundError,ProcessLookupError,PermissionError):pass
if killed:
 print('ORPHANED_EXPERIMENT_RANKS_KILLED',killed,flush=True);time.sleep(2)

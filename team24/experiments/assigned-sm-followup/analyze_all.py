"""Run every trial analysis in a fresh process to bound memory usage."""
from pathlib import Path
import subprocess,sys,json
root=Path(__file__).resolve().parent
for case in ['short','long']:
 p=root/case
 if not (p/'profiled.json').exists():continue
 for trace in sorted(p.glob('assigned.trial-*.csv')):
  out=p/(trace.stem+'-analysis/dependency-analysis.json')
  if out.exists():continue
  with (p/(trace.stem+'-analysis.log')).open('w') as f:
   subprocess.run([sys.executable,str(root/'analyze_trial.py'),str(trace),'--graph',str(p/'task_graph_0.json')],stdout=f,stderr=subprocess.STDOUT,check=True)
  print(case,trace.name,'validated',flush=True)

from pathlib import Path
import sys,json,statistics
root=Path(sys.argv[1]);reference=json.loads((root/'compile-fifo/output.json').read_text())['token_ids'];summary={}
for folder in sorted(root.iterdir()):
 if not folder.is_dir() or not (folder/'exit-code.txt').exists():continue
 code=int((folder/'exit-code.txt').read_text());row={'exit_code':code};summary[folder.name]=row
 if code:continue
 metrics=[]
 for rank in range(4):
  raw=json.loads((folder/f'rank{rank}.trials.json').read_text());trials=[t for t in raw['trials'] if t['measured']]
  assert all(t['token_ids_by_request']==[reference] for t in trials),(folder,rank,'token mismatch')
  metrics.append([t['gpu_elapsed_ms'] for t in trials])
 values=[max(x[i] for x in metrics) for i in range(len(metrics[0]))]
 row.update(trials_max_rank_ms=values,mean_ms=statistics.mean(values),min_ms=min(values),max_ms=max(values),all_tokens_match=True)
 if folder.name.startswith('profile-'):
  for rank in range(4):assert (folder/f'assigned.rank{rank}.trial-00.validation.json').exists()
  row['profiler_exports_present']=True
 if folder.name.startswith('compile-') and folder.name!='compile-fifo':
  audits=[json.loads((folder/'compiled'/f'dispatch_audit_rank{r}.json').read_text()) for r in range(4)]
  assert all(a['exactly_once'] and a['same_worker_residue'] for a in audits)
  row['changed_slots_per_rank']=audits[0]['changed_slots_per_rank']
(root/'summary.json').write_text(json.dumps({'reference_tokens':reference,'cases':summary},indent=2)+'\n')
print('VALIDATED_CASES',json.dumps(summary),flush=True)
# Decode only after all three profile exports exist. This script is frozen
# before the GPU job starts; it is never edited during execution.
if all((root/f'profile-{p}'/'output.json').exists() for p in ['fifo','static_control','static_critical']) and not (root/'profile-analysis-summary.json').exists():
 import subprocess
 subprocess.run([sys.executable,str(root/'analyze-profiles.py'),str(root)],check=True)

import json,pathlib,sys,statistics
root=pathlib.Path(sys.argv[1]);out={}
for folder in sorted(root.glob('[14]g-*')):
 if not folder.is_dir():continue
 code=int((folder/'exit-code.txt').read_text());entry={'exit_code':code}
 if code==0:
  d=json.loads((folder/'output.json').read_text());n=4 if folder.name.startswith('4g') else 1
  ref=json.loads((root/f'{n}g-fifo-w96-s12/output.json').read_text())['token_ids']
  assert d['token_ids']==ref,(folder.name,'token mismatch')
  for rank in range(n):
   rd=json.loads((folder/f'rank{rank}.trials.json').read_text())
   measured=[t for t in rd['trials'] if t['measured']]
   assert len(measured)==5
   assert all(t['token_ids_by_request']==[ref] for t in measured),(folder.name,rank)
  # Use max CUDA-event elapsed time over ranks, paired by trial; no clock subtraction.
  rank_times=[]
  for rank in range(n):
   rd=json.loads((folder/f'rank{rank}.trials.json').read_text())
   rank_times.append([t['gpu_elapsed_ms'] for t in rd['trials'] if t['measured']])
  values=[max(x[i] for x in rank_times) for i in range(5)]
  entry.update(trials_max_rank_ms=values,mean_ms=statistics.mean(values),min_ms=min(values),max_ms=max(values),
   queue_policy=d['queue_policy'],workers=d['num_workers'],scheduler_blocks=d['num_scheduler_blocks'],
   prompt_length=d['prompt_length'],tokens=d['token_ids'],all_rank_trial_tokens_match=True)
 out[folder.name]=entry
for key,d in out.items():
 if d['exit_code']==0:
  n=key[0];b=out[f'{n}g-fifo-w96-s12']['mean_ms'];d['relative_latency_change_pct']=100*(d['mean_ms']/b-1)
(root/'alternatives-summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))

# Optional diagnostic phase, run within the same allocated GPU job.
import os,subprocess
repeat_script=root/'repeat-best.sh'
if os.environ.get('SLURM_JOB_ID') and repeat_script.exists():
    subprocess.run(['bash',str(repeat_script)],check=True)
profile_script=root/'profile-selected.sh'
if os.environ.get('SLURM_JOB_ID') and profile_script.exists():
    subprocess.run(['bash',str(profile_script)],check=True)

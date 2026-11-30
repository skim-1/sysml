"""Zero-lending controls must execute no borrowed work; anchor stays active."""
from pathlib import Path
import json,sys
root=Path(sys.argv[1]);checked=[]
for folder in sorted(root.iterdir()):
    if not folder.is_dir() or not(folder/'output.json').exists():continue
    cfg=json.loads((folder/'case-config.json').read_text())
    if cfg['policy']!='dynamic_state':continue
    workers=cfg['workers'];loans=cfg['loans']
    for rank in range(4):
        trials=json.loads((folder/f'rank{rank}.trials.json').read_text())['trials']
        for trial in trials:
            values=trial['runtime_stats']['dynamic_worker_role_and_task_counts']
            assert len(values)==2*workers
            if cfg['identity_control'].startswith('zero_'):
                assert workers==100 and loans==0 and not any(values)
            else:
                assert folder.name=='active-anchor' and workers==104 and loans==4
                assert not any(values[:200])
                for w in range(100,104):assert values[2*w]==85 and values[2*w+1]==4879
            checked.append(dict(case=folder.name,rank=rank,trial=trial['trial'],loans=loans,zero_role_counters=not any(values)))
(root/'zero-role-validation.json').write_text(json.dumps(dict(checked_rank_trials=len(checked),all_controls_have_no_borrowed_work=True,rank_trials=checked),indent=2)+'\n')
print('PASS:',len(checked),'dynamic rank/trial records; zero lenders in identity controls; active anchor retains 85 returns')

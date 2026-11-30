from pathlib import Path
import json,sys
p=Path(sys.argv[1]);previous=Path(sys.argv[2]);parent=json.loads((previous/'validated-parent.json').read_text())
compiled=Path(parent['compiled']);cap=parent['cap'];entry=parent['entry']
profile=(previous/'profile-candidate/compiled') if parent['accepted_new_incumbent'] else previous.parent/'zero-split-confirmation-20261123-28/profile-candidate/compiled'
if not(profile/'kernel_metadata_rank0.json').exists():profile=None
for r in range(4):
    m=json.loads((compiled/f'kernel_metadata_rank{r}.json').read_text())
    assert m['runtime_policy']=='dynamic_state' and m['identity_control']=='zero_split'
    assert m['num_workers']==100 and m['num_local_schedulers']==32 and m['num_remote_schedulers']==0
    assert m.get('queue_prefetch_cap',16)==cap and m.get('zero_static_entry',0)==entry
if profile:
    m=json.loads((profile/'kernel_metadata_rank0.json').read_text())
    assert m.get('queue_prefetch_cap',16)==cap and m.get('zero_static_entry',0)==entry
(p/'parent-config.txt').write_text(f'{compiled} {cap} {entry} {profile or "none"}\n')
(p/'parent.json').write_text(json.dumps(dict(parent,profile_compiled=str(profile) if profile else None),indent=2)+'\n')
print('Using independently validated parent:',compiled)

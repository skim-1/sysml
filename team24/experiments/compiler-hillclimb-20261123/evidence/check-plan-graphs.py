"""Check descriptor/event identity up to the declared task permutation."""
from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1]);reference=p/'compile-reference/compiled'
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
rows=[]
for folder in sorted(p.iterdir()):
    if not folder.is_dir() or not (folder/'output.json').exists():continue
    compiled=folder/'compiled';plan=compiled/'compiled-schedule.json'
    manifest=json.loads(plan.read_text()) if plan.exists() else None
    for r in range(4):
        g=json.loads((compiled/f'task_graph_rank{r}.json').read_text())
        orig=json.loads((reference/f'task_graph_rank{r}.json').read_text())
        mapping=manifest['ranks'][r]['new_slot_to_original_task'] if manifest else list(range(len(orig['all_tasks'])))
        assert sorted(mapping)==list(range(len(orig['all_tasks'])))
        assert g['all_events']==orig['all_events'] and g['first_tasks']==orig['first_tasks']
        assert g['all_tasks']==[orig['all_tasks'][t] for t in mapping]
        assert mapping[:2]==[0,1] and mapping[-1]==len(mapping)-1
        if manifest:
            lib=next(compiled.glob(f'mpk_launcher_rank{r}.*.so'))
            source=next(Path(manifest['original_compiled_directory']).glob(f'mpk_launcher_rank{r}.*.so'))
            assert digest(lib)==digest(source),('runtime code changed',folder,r)
        rows.append(dict(case=folder.name,rank=r,moved_slots=sum(i!=t for i,t in enumerate(mapping)),
                         descriptors_identical_under_permutation=True,event_graph_unchanged=True,
                         binary_identical_to_its_fifo_reference=True))
(p/'graph-plan-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
checks=p/'correctness-analysis.json'
if checks.exists():
    for r in json.loads(checks.read_text())['rank_trials']:
        assert r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count']
        assert not r['attention_reduction_mismatching_elements'] and not r['mlp_reduction_mismatching_elements']
        assert len(r['same_prefix_comparison'])==4 and all(v['mismatching_elements']==0 for v in r['same_prefix_comparison'].values())
print('PASS: descriptor permutations, events, first tasks, and FIFO library identity:',len(rows))

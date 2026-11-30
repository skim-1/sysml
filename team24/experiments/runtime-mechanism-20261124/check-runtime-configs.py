from pathlib import Path
import json,sys
p=Path(sys.argv[1]);checked=0
for folder in sorted(p.iterdir()):
    if not folder.is_dir() or not(folder/'output.json').exists():continue
    cfg=json.loads((folder/'case-config.json').read_text())
    for rank in range(4):
        meta=json.loads((folder/'compiled'/f'kernel_metadata_rank{rank}.json').read_text())
        assert meta.get('queue_prefetch_cap',16)==cfg['prefetch_cap']
        assert meta.get('zero_static_entry',0)==cfg['static_entry']
        trials=json.loads((folder/f'rank{rank}.trials.json').read_text())['trials']
        for t in trials:
            if cfg['kind']=='zero':assert not any(t['runtime_stats']['dynamic_worker_role_and_task_counts'])
            actual=t['runtime_stats'].get('worker_queue_compiled_cap_slots_and_entry')
            if actual is not None:
                cap,slots,entry=actual;assert cap==cfg['prefetch_cap'] and 1<=slots<=cap and entry==cfg['static_entry']
            if folder.name.startswith(('compile-prefetch','compile-prune','compile-identity')) or (folder.name.endswith('-candidate') and cfg['mode']!='nsys'):
                assert actual is not None,(folder,'missing compiled-configuration witness')
            checked+=1
checks=json.loads((p/'correctness-analysis.json').read_text())['rank_trials']
for r in checks:
    assert r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count']
    assert not r['attention_reduction_mismatching_elements'] and not r['mlp_reduction_mismatching_elements']
    assert len(r['same_prefix_comparison'])==4 and all(v['mismatching_elements']==0 for v in r['same_prefix_comparison'].values())
(p/'runtime-config-validation.json').write_text(json.dumps(dict(checked_rank_trials=checked,all_numerical_and_config_checks_pass=True),indent=2)+'\n')
print('PASS: numerical checks, actual compiled queue capacities/entry and zero borrowing:',checked)

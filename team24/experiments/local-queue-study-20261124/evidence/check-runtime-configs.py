from pathlib import Path
import json,sys
p=Path(sys.argv[1]);checked=0;layouts={}
for folder in sorted(p.iterdir()):
    if not folder.is_dir() or not(folder/'output.json').exists():continue
    cfg=json.loads((folder/'case-config.json').read_text())
    expected=[cfg['single_local_queue'],cfg['skip_unused_epoch_work'],cfg['runtime_config_cold_tail']]
    for rank in range(4):
        meta=json.loads((folder/'compiled'/f'kernel_metadata_rank{rank}.json').read_text())
        for field,value in zip(['single_local_queue','skip_unused_epoch_work','runtime_config_cold_tail'],expected):assert meta.get(field,0)==value
        assert meta.get('queue_prefetch_cap',16)==cfg['prefetch_cap'] and meta.get('zero_static_entry',0)==cfg['static_entry']
        if cfg['single_local_queue']:assert meta['num_remote_schedulers']==0 and meta['mode']=='offline'
        trials=json.loads((folder/f'rank{rank}.trials.json').read_text())['trials']
        for t in trials:
            stats=t['runtime_stats']
            if cfg['kind']=='zero':assert not any(stats['dynamic_worker_role_and_task_counts'])
            flags=stats.get('compiled_queue_epoch_layout_flags')
            if flags is not None:
                assert flags==expected
                layouts[folder.name]=stats['runtime_config_size_tasks_events_queues_offsets']
            if folder.name not in ['compile-reference','compile-parent','profile-reference'] and not folder.name.endswith('-reference'):assert flags is not None
            actual=stats.get('worker_queue_compiled_cap_slots_and_entry')
            if actual is not None:
                cap,slots,entry=actual;assert cap==cfg['prefetch_cap'] and 1<=slots<=cap and entry==cfg['static_entry']
            checked+=1
checks=json.loads((p/'correctness-analysis.json').read_text())['rank_trials']
for r in checks:
    assert r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count']
    assert not r['attention_reduction_mismatching_elements'] and not r['mlp_reduction_mismatching_elements']
    assert len(r['same_prefix_comparison'])==4 and all(v['mismatching_elements']==0 for v in r['same_prefix_comparison'].values())
if 'compile-coldtail' in layouts and 'compile-singlefifo' in layouts:
    assert layouts['compile-coldtail'][1:]==layouts['compile-singlefifo'][1:],('hot fields did not regain FIFO offsets',layouts)
(p/'runtime-config-validation.json').write_text(json.dumps(dict(checked_rank_trials=checked,all_numerical_and_config_checks_pass=True,runtime_config_layouts=layouts),indent=2)+'\n')
print('PASS: tensor/counter checks, actual queue/epoch/layout configuration and scope:',checked)

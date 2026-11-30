from pathlib import Path
import json,sys
p=Path(sys.argv[1]);checked=0;sizes={}
for f in sorted(p.iterdir()):
 if not f.is_dir() or not(f/'output.json').exists():continue
 cfg=json.loads((f/'case-config.json').read_text());expected=cfg['ring_index_mask'];store=cfg['single_producer_store'];variant=cfg['trigger_metadata_mode'];mode=cfg['counter_layout_mode']
 for rank in range(4):
  meta=json.loads((f/'compiled'/f'kernel_metadata_rank{rank}.json').read_text())
  assert meta.get('ring_index_mask',0)==expected
  assert meta.get('queue_prefetch_cap',16)==16 and meta.get('zero_static_entry',0)==0
  assert all(meta.get(k,0)==0 for k in ['single_local_queue','skip_unused_epoch_work','runtime_config_cold_tail','queue_publish_batch'])
  assert meta['local_reduce_ready'] and meta['communication_buffers']==2
  assert meta['num_workers']==100 and meta['num_local_schedulers']==32 and meta['num_remote_schedulers']==0
  for t in json.loads((f/f'rank{rank}.trials.json').read_text())['trials']:
   stats=t['runtime_stats']
   if cfg['kind']=='zero':assert not any(stats['dynamic_worker_role_and_task_counts'])
   actual=stats.get('compiled_ring_index_mask')
   if actual is not None:assert actual==expected,(f,actual,expected)
   elif expected!=0 or f.name=='compile-control':raise AssertionError('missing compiled dispatch witness')
   proof=stats.get('compiled_single_store_proof')
   if proof is not None:assert proof==[store,4709 if store else 0],(f,proof,store)
   elif store or f.name=='compile-control':raise AssertionError('missing compiled single-store proof')
   assert meta.get('single_producer_store',0)==store
   actual=stats.get('compiled_trigger_metadata_mode')
   if actual is not None:assert actual==[variant,4709 if variant in (2,3) else 0],(f,actual,variant)
   elif variant or f.name=='compile-control':raise AssertionError('missing actual compiled metadata witness')
   assert meta.get('trigger_metadata_mode',0)==variant
   actual=stats.get('compiled_counter_layout')
   if actual is not None:
    expected_capacity=11338 if mode==0 else ((11338+255)//256)*256 if mode==1 else 11338*(4 if mode==2 else 16)
    assert actual[:4]==[mode,11338,expected_capacity,8],(f,actual,mode)
    assert len(actual)==6 and actual[4]>0 and 0<=actual[5]<128 and actual[5]%8==0
    sizes.setdefault(cfg['mode']=='profile',set()).add(actual[4])
   elif mode or f.name=='compile-control':raise AssertionError('Missing compiled physical counter-layout witness')
   assert meta.get('counter_layout_mode',0)==mode
   assert not meta.get('stable_root_assignment',False)
   checked+=1
assert all(len(v)==1 for v in sizes.values()),('RuntimeConfig sizeof differs among variants within a profiling scope',sizes)
checks=json.loads((p/'correctness-analysis.json').read_text())['rank_trials']
for r in checks:
 assert r['passes']==17
 assert r['matches_fifo'] and not r['counter_mismatch_count'] and not r['bad_partial_count']
 assert not r['attention_reduction_mismatching_elements'] and not r['mlp_reduction_mismatching_elements']
 assert len(r['same_prefix_comparison'])==4 and all(v['mismatching_elements']==0 for v in r['same_prefix_comparison'].values())
(p/'runtime-config-validation.json').write_text(json.dumps(dict(checked_rank_trials=checked,all_numerical_and_config_checks_pass=True),indent=2)+'\n')
print('PASS: numerical checks and compiled event counter layout, ring indexing and single-store proof:',checked)

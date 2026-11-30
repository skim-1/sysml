from pathlib import Path
import json,sys,statistics as st
p=Path(sys.argv[1]);lat={r['case']:r for r in json.loads((p/'latency-summary.json').read_text())}
names=['single','noepoch','coldtail','singlefifo'];rows=[]
for name in names:
    cases=[r for key,r in lat.items() if key==f'compile-{name}' or key.startswith('mechanism-') and key.endswith('-'+name)]
    assert len(cases)==(1 if name=='singlefifo' else 3)
    assert all(r['measured_invocations']==30 and r['incorrect_invocations']==0 for r in cases)
    rows.append(dict(candidate='compile-'+name,process_medians_ms=[r['median_max_rank_ms'] for r in cases],
                     mean_process_median_ms=st.mean(r['median_max_rank_ms'] for r in cases)))
winner=min(rows,key=lambda r:(r['mean_process_median_ms'],r['candidate']));name=winner['candidate']
cfg=json.loads((p/name/'case-config.json').read_text())
fields=[name,cfg['kind'],cfg['prefetch_cap'],cfg['static_entry'],cfg['single_local_queue'],cfg['skip_unused_epoch_work'],cfg['runtime_config_cold_tail']]
(p/'selected-config.txt').write_text(' '.join(map(str,fields))+'\n');(p/'selected-name.txt').write_text(name+'\n')
(p/'screening-selection.json').write_text(json.dumps(dict(selected=name,candidates=rows,rule='Smallest mean of screening/descriptive process medians, independent paired confirmation follows'),indent=2)+'\n')
print('Selected for independent confirmation:',name)

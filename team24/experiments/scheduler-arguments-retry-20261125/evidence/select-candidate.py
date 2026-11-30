from pathlib import Path
import json,sys,statistics as st
p=Path(sys.argv[1]);rows=json.loads((p/'latency-summary.json').read_text());candidates=[]
for arm in [r['name'] for r in json.loads((p/'effective-plan.json').read_text())['candidates']]:
 a=[r for r in rows if r['case']==f'compile-{arm}' or r['case'].startswith('mechanism-') and r['case'].endswith('-'+arm)]
 assert len(a)==3 and all(r['incorrect_invocations']==0 and r['measured_invocations']==30 for r in a)
 candidates.append(dict(candidate='compile-'+arm,process_medians_ms=[r['median_max_rank_ms'] for r in a],mean_process_median_ms=st.mean(r['median_max_rank_ms'] for r in a)))
best=min(candidates,key=lambda r:(r['mean_process_median_ms'],r['candidate']));name=best['candidate'];cfg=json.loads((p/name/'case-config.json').read_text())
(p/'selected-name.txt').write_text(name+'\n');(p/'selected-config.txt').write_text(f'{name} {cfg["scheduler_argument_mode"]}\n')
(p/'screening-selection.json').write_text(json.dumps(dict(selected=name,candidates=candidates,rule='Smallest mean of three screen process medians, independent confirmation follows'),indent=2)+'\n')
print('Selected:',name)

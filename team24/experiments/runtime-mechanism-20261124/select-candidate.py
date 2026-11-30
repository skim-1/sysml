from pathlib import Path
import json,sys
p=Path(sys.argv[1]);lat={r['case']:r for r in json.loads((p/'latency-summary.json').read_text())}
names=['compile-prune','compile-prefetch4','compile-prefetch8','compile-prefetch20']
rows=[lat[n] for n in names];assert all(r['measured_invocations']==30 and r['incorrect_invocations']==0 for r in rows)
for i,kind in enumerate('fifo sync zero zero sync fifo fifo zero sync'.split(),1):
    folder=p/f'nsys-{i}-{kind}';assert (folder/'exit-code.txt').read_text().strip()=='0'
    for rank in range(4):
        assert (folder/f'nsight.rank{rank}.nsys-rep').exists(),folder
        t=json.loads((folder/f'rank{rank}.trials.json').read_text())['trials'];assert len(t)==13 and sum(r['measured'] for r in t)==3
winner=min(rows,key=lambda r:(r['median_max_rank_ms'],r['case']));name=winner['case'];cfg=json.loads((p/name/'case-config.json').read_text())
(p/'selected-config.txt').write_text(f'{name} {cfg["prefetch_cap"]} {cfg["static_entry"]}\n')
(p/'selected-name.txt').write_text(name+'\n')
(p/'screening-selection.json').write_text(json.dumps(dict(selected=name,cap=cfg['prefetch_cap'],entry=cfg['static_entry'],candidates=rows,
    rule='Smallest screening process median among four new candidates; separate confirmation versus previously validated zero-lending path'),indent=2)+'\n')
print('Selected for independent confirmation:',name,cfg['prefetch_cap'],cfg['static_entry'])

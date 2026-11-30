from pathlib import Path
import sys,json,numpy as np
p=Path(sys.argv[1]);rows=[]
for folder in sorted(p.iterdir()):
 if not folder.is_dir() or not(folder/'output.json').exists():continue
 if json.loads((folder/'case-config.json').read_text())['mode'] in ('profile','osprofile','nsys'):continue
 ranks=[json.loads((folder/f'rank{r}.trials.json').read_text())['trials'] for r in range(4)]
 assert len({len(t) for t in ranks})==1
 measured=[i for i,t in enumerate(ranks[0]) if t['measured']]
 elapsed=np.array([[ranks[r][i]['gpu_elapsed_ms'] for r in range(4)] for i in measured]);calls=elapsed.max(axis=1)
 rows.append({'case':folder.name,'measured_invocations':len(measured),'incorrect_invocations':len({i for i in range(len(ranks[0])) if any(ranks[r][i]['token_ids_by_request'][0]!=[151667,198,32313] for r in range(4))}),'median_max_rank_ms':float(np.median(calls)),'min_max_rank_ms':float(calls.min()),'max_max_rank_ms':float(calls.max()),'rank0_median_ms':float(np.median(elapsed[:,0])),'per_invocation_max_rank_ms':calls.tolist()})
(p/'latency-summary.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))

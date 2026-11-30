from pathlib import Path
import json,csv,statistics
p=Path(__file__).resolve().parent
out={'scope':'Qwen3-8B; batch 1; 1 A100; two prompt lengths; 5 measured trials per mode per prompt','cases':{}}
tr=[]
def stats(v):return {'mean':statistics.mean(v),'sd':statistics.stdev(v),'min':min(v),'max':max(v),'values':v}
for case in ['short','long']:
 d=p/case;meta=json.loads((d/'case.json').read_text());profiles=json.loads((d/'profiled.json').read_text());base=json.loads((d/'baseline.json').read_text())
 a=[json.loads((d/f'assigned.trial-{i:02d}-analysis/dependency-analysis.json').read_text())for i in range(5)]
 assert all(x['validated_iterations']==a[0]['validated_iterations']for x in a)
 for x in a:assert x['same_queue_possible_head_blocking']['candidate_intersections']==0 or x['same_queue_possible_head_blocking']['candidate_intersections']>=x['same_queue_definite_head_blocking']['candidate_intersections']
 result={'case':meta,'graph_iterations':a[0]['validated_iterations'],'compute_tasks_per_iteration':a[0]['compute_tasks_per_iteration'],'attention_tasks_per_iteration':a[0]['attention_events']//a[0]['validated_iterations'],'baseline_latency_ms':stats([t['gpu_elapsed_ms']for t in base['benchmark_trials']if t['measured']]),'profiled_latency_ms':stats([t['gpu_elapsed_ms']for t in profiles['benchmark_trials']if t['measured']])}
 for k in ['recorded_span_ms','work_bound_ms','work_gap_ms','critical_path_bound_ms','span_minus_tighter_bound_ms','attention_work_ms_per_iteration']:result[k]=stats([x[k]for x in a])
 for k in ['normalized_phases_ms','normalized_residual_ms']:result[k]={n:stats([x[k][n]for x in a])for n in a[0][k]}
 result['coexistence_wall_ms']=stats([x['definite_coexistence_runs']['total_ns']/1e6 for x in a])
 result['coexistence_median_window_us']=stats([x['definite_coexistence_runs']['median_ns']/1e3 for x in a])
 result['coexistence_window_count']=[x['definite_coexistence_runs']['count']for x in a]
 result['confirmed_same_queue_head_blocking_count']=[x['same_queue_definite_head_blocking']['candidate_intersections']for x in a]
 result['possible_same_queue_head_blocking_count']=[x['same_queue_possible_head_blocking']['candidate_intersections']for x in a]
 result['poll_ms_per_graph']=stats([x['normalized_phases_ms']['worker_dependency_poll']/x['validated_iterations']for x in a])
 result['poll_span_fraction']=stats([x['normalized_phases_ms']['worker_dependency_poll']/x['recorded_span_ms']for x in a])
 result['attention_mean_tile_us']=stats([x['attention_work_ms_per_iteration']*1000/result['attention_tasks_per_iteration']for x in a])
 out['cases'][case]=result
 for i,x in enumerate(a):tr.append({'case':case,'trial':i+1,**{k:x[k]for k in ['recorded_span_ms','work_bound_ms','work_gap_ms','critical_path_bound_ms','span_minus_tighter_bound_ms']}})
(p/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
with (p/'trial-bounds.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(tr[0]));w.writeheader();w.writerows(tr)
for k,v in out['cases'].items():print(k,json.dumps({n:x for n,x in v.items()if n not in ['normalized_residual_ms','normalized_phases_ms']},indent=2))

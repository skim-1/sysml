"""Summarize the fixed three-arm experiment without pooling screening trials."""
from pathlib import Path
import csv,json,statistics as st,sys

root=Path(sys.argv[1])
assert json.loads((root/'completeness-validation.json').read_text())['all_planned_cases_present_and_numerically_valid']
lat={r['case']:r for r in json.loads((root/'latency-summary.json').read_text())}
checks=json.loads((root/'correctness-analysis.json').read_text())['rank_trials']
selected=json.loads((root/'fast-selection.json').read_text())
arms={}
for kind in ['reference','whole','fast']:
    records=sorted([r for name,r in lat.items() if name.startswith('repeat-') and name.endswith('-'+kind)],key=lambda r:int(r['case'].split('-')[1]))
    assert len(records)==4
    values=[r['median_max_rank_ms'] for r in records]
    arms[kind]=dict(processes=[r['case'] for r in records],process_medians_ms=values,
                    median_process_median_ms=st.median(values),mean_process_median_ms=st.mean(values),
                    process_median_min_ms=min(values),process_median_max_ms=max(values),measured_invocations=120)
blocks=[]
for start in [1,4,7,10]:
    block=[r for name,r in lat.items() if name.startswith('repeat-') and start<=int(name.split('-')[1])<start+3]
    assert len(block)==3
    by_kind={r['case'].rsplit('-',1)[1]:r['median_max_rank_ms'] for r in block}
    blocks.append(dict(block=(start-1)//3+1,**by_kind,
                       reference_minus_chunks_ms=by_kind['reference']-by_kind['fast'],
                       whole_minus_chunks_ms=by_kind['whole']-by_kind['fast']))
ref=arms['reference']['median_process_median_ms'];whole=arms['whole']['median_process_median_ms'];fast=arms['fast']['median_process_median_ms']
summary=dict(selected_chunk_rows=selected['configuration']['lending_chunk_rows'],
             metric='Per-process median of maximum-rank CUDA-event invocation duration, milliseconds',
             screening_samples_excluded=True,arms=arms,balanced_three_process_blocks=blocks,
             reference_minus_chunks_ms=ref-fast,whole_minus_chunks_ms=whole-fast,
             chunks_latency_reduction_percent_vs_reference=100*(ref-fast)/ref,
             chunks_latency_reduction_percent_vs_whole=100*(whole-fast)/whole,
             all_rank_trial_checks=len(checks),exact_graph_comparisons=len(json.loads((root/'identical-task-graphs.json').read_text())),
             limit='One allocation, one model, batch 1, one prompt, four A100s. Ranks and repeated invocations within a process are not independent process trials. A favorable median alone is not a confirmed general speedup.')
(root/'confirmation-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (root/'holdout-blocks.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(blocks[0]));w.writeheader();w.writerows(blocks)
print(json.dumps(summary,indent=2))

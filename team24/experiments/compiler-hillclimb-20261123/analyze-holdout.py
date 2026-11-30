from pathlib import Path
import json,statistics as st,sys
p=Path(sys.argv[1]);lat={r['case']:r for r in json.loads((p/'latency-summary.json').read_text())}
order='reference candidate candidate reference reference candidate candidate reference reference candidate candidate reference'.split()
arms={k:[] for k in ['reference','candidate']};pairs=[]
for block in range(6):
    row={}
    for j in range(2):
        i=block*2+j+1;kind=order[i-1];case=f'repeat-{i}-{kind}';assert case in lat
        value=lat[case]['median_max_rank_ms'];arms[kind].append(value);row[kind]=value
    row['benefit_ms']=row['reference']-row['candidate'];pairs.append(row)
delta=[r['benefit_ms'] for r in pairs];mean=st.mean(delta);half=2.570581835636305*st.stdev(delta)/(6**.5)
result=dict(selected=(p/'selected-name.txt').read_text().strip(),fresh_pairs=pairs,
    arms={k:dict(process_medians_ms=v,median_process_ms=st.median(v),mean_process_ms=st.mean(v),range_ms=[min(v),max(v)]) for k,v in arms.items()},
    mean_paired_benefit_ms=mean,descriptive_95pct_t_interval_ms=[mean-half,mean+half],
    median_ratio_speedup=st.median(arms['reference'])/st.median(arms['candidate']),
    interval_excludes_no_benefit=mean-half>0,
    limits=['Screening excluded. Six process pairs are the uncertainty units, not 360 repeated invocations.',
            'Single workload/allocation. Conditional candidate selection uses separate screening data.',
            'Fixed-duration training bounds are not predictions for uninstrumented latency.'])
(p/'holdout-summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

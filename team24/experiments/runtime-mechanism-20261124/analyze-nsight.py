"""Match Nsight GPU kernels to the existing per-rank CUDA-event measurements.
The remainder includes host gaps and other device work; it is not a measured
scheduler-overhead category. All comparisons use rank-local durations only.
"""
from pathlib import Path
import csv,json,sqlite3,statistics as st,subprocess,sys
p=Path(sys.argv[1]);rows=[];processes=[]
for folder in sorted(p.glob('nsys-*')):
    if not(folder/'output.json').exists():continue
    config=json.loads((folder/'case-config.json').read_text());by_rank=[]
    for rank in range(4):
        report=folder/f'nsight.rank{rank}.nsys-rep';database=report.with_suffix('.sqlite')
        if not database.exists():
            subprocess.run(['nsys','export','--type','sqlite','--output',str(database),str(report)],check=True,stdout=subprocess.DEVNULL)
        db=sqlite3.connect(f'file:{database}?mode=ro',uri=True);db.row_factory=sqlite3.Row
        strings=dict(db.execute('SELECT id,value FROM StringIds'))
        kernels=[dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start')]
        for r in kernels:r['name']=strings[r['demangledName']]
        persistent=[r for r in kernels if r['name'].startswith('persistent_kernel(')]
        prepare=[r for r in kernels if r['name'].startswith('prepare_kernel(')]
        assert len(persistent)==len(prepare)==3,(folder.name,rank,len(persistent),len(prepare))
        nvtx=[]
        for raw in db.execute('SELECT start,end,text,textId FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start'):
            text=raw['text'] or strings.get(raw['textId'],'')
            if text.startswith('MPK measured trial '):nvtx.append(dict(start=raw['start'],end=raw['end'],text=text))
        assert len(nvtx)==3,(folder,rank,'missing measured NVTX ranges',len(nvtx))
        trials=json.loads((folder/f'rank{rank}.trials.json').read_text())['trials'];measured=[r for r in trials if r['measured']]
        assert len(measured)==3 and len(trials)==13
        rr=[]
        for i,(ker,pre,trial,mark) in enumerate(zip(persistent,prepare,measured,nvtx)):
            assert mark['text']==f'MPK measured trial {i}'
            assert mark['start']<=pre['start']<pre['end']<=ker['start']<ker['end']<=mark['end']
            gpu=(ker['end']-ker['start'])/1e6;reset=(pre['end']-pre['start'])/1e6;elapsed=trial['gpu_elapsed_ms']
            residual=elapsed-gpu-reset;assert residual>=-.01,(folder,rank,i,residual)
            api=[]
            for a in db.execute('SELECT nameId,start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=? AND end<=?',(mark['start'],mark['end'])):
                name=strings[a['nameId']]
                if name.startswith(('cudaStreamSynchronize','cudaDeviceSynchronize')):api.append(dict(name=name,duration_ms=(a['end']-a['start'])/1e6))
            row=dict(case=folder.name,kind=config['kind'],rank=rank,measured_invocation=i,
                     event_invocation_ms=elapsed,persistent_kernel_ms=gpu,prepare_kernel_ms=reset,
                     residual_ms=residual,device_id=ker['deviceId'],grid_x=ker['gridX'],block_x=ker['blockX'],
                     registers_per_thread=ker['registersPerThread'],static_shared_bytes=ker['staticSharedMemory'],
                     dynamic_shared_bytes=ker['dynamicSharedMemory'],nvtx_range_ms=(mark['end']-mark['start'])/1e6,
                     cuda_stream_sync_calls=sum(a['name'].startswith('cudaStreamSynchronize') for a in api),
                     cuda_sync_api_ranges=api)
            rows.append(row);rr.append(row)
        by_rank.append(rr);db.close()
    per_call=[]
    for i in range(3):
        slow=max(range(4),key=lambda r:by_rank[r][i]['event_invocation_ms']);r=by_rank[slow][i]
        per_call.append(dict(measured_invocation=i,event_slowest_rank=slow,event_invocation_ms=r['event_invocation_ms'],
            same_rank_persistent_ms=r['persistent_kernel_ms'],same_rank_prepare_ms=r['prepare_kernel_ms'],same_rank_residual_ms=r['residual_ms'],
            maximum_rank_persistent_ms=max(by_rank[r][i]['persistent_kernel_ms'] for r in range(4))))
    processes.append(dict(case=folder.name,kind=config['kind'],measured_invocations=3,invocations=per_call,
        mean_event_ms=st.mean(r['event_invocation_ms'] for r in per_call),
        mean_same_rank_persistent_ms=st.mean(r['same_rank_persistent_ms'] for r in per_call),
        mean_same_rank_prepare_ms=st.mean(r['same_rank_prepare_ms'] for r in per_call),
        mean_same_rank_residual_ms=st.mean(r['same_rank_residual_ms'] for r in per_call),
        median_maximum_rank_persistent_ms=st.median(r['maximum_rank_persistent_ms'] for r in per_call)))
    print('NSIGHT_MATCHED',folder.name,flush=True)
assert len(processes)==9 and len(rows)==108
comparisons=[]
for block in range(3):
    group={r['kind']:r for r in processes if (int(r['case'].split('-')[1])-1)//3==block};assert set(group)=={'fifo','sync','zero'}
    for other in ['sync','zero']:
        delta={k:group['fifo'][k]-group[other][k] for k in ['mean_event_ms','mean_same_rank_persistent_ms','mean_same_rank_prepare_ms','mean_same_rank_residual_ms']}
        assert abs(delta['mean_event_ms']-sum(v for k,v in delta.items() if k!='mean_event_ms'))<1e-6
        comparisons.append(dict(block=block+1,comparison='fifo-minus-'+other,benefit_components_ms=delta))
result=dict(processes=processes,rank_invocations=rows,comparisons=comparisons,limits=[
    'Three fresh Nsight processes per arm, three captured invocations each. These are instrumented observations, separate from bare timing.',
    'The same slowest-CUDA-event rank is used for additive accounting within each invocation; maximum-kernel duration may select another rank.',
    'Residual is event interval minus persistent and prepare kernels. It includes host/launch gaps and other device work; it is not pure host or scheduler time.',
    'CUDA API synchronization ranges overlap device work and must not be added as independent costs.',
    'Rank-local durations are compared; no cross-GPU absolute clock alignment is assumed.'])
(p/'nsight-mechanism.json').write_text(json.dumps(result,indent=2)+'\n')
with (p/'nsight-invocations.csv').open('w',newline='') as f:
    flat=[{k:v for k,v in r.items() if k!='cuda_sync_api_ranges'} for r in rows]
    w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
print('PASS: 36 Nsight reports, 108 measured rank invocations, exact additive component accounting')

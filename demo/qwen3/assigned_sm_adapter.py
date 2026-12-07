"""MPK integration/export adapter; imports the unmodified assigned profiler."""
import csv,json
from pathlib import Path
import torch
from sm_profiler import SmProfiler
NAMES={0:'worker_lifetime',1:'worker_queue_wait_and_load',2:'worker_dependency_poll',3:'worker_completion_signaling',4:'scheduler_lifetime',5:'scheduler_queue_wait',6:'scheduler_event_processing',7:'scheduler_prepare_batch',29:'graph_iteration_start',30:'worker_block_barrier'}
NAMES[31]='communication_task'
TASKS=['EMBEDDING','RMS_NORM_LINEAR','ATTENTION_1','ATTENTION_2','SILU_MUL_LINEAR','ALLREDUCE','REDUCE','LINEAR_WITH_RESIDUAL','ARGMAX','ARGMAX_PARTIAL','ARGMAX_REDUCE','FIND_NGRAM_PARTIAL','FIND_NGRAM_GLOBAL','TARGET_VERIFY_GREEDY','SINGLE_BATCH_EXTEND_ATTENTION','PAGED_ATTENTION_1','PAGED_ATTENTION_2','SILU_MUL','RMS_NORM','LINEAR','IDENTITY']
NAMES.update({8+i:'compute_'+name for i,name in enumerate(TASKS)})
# Slot 19 (FIND_NGRAM_PARTIAL) is unused by dense Qwen3; work stealing records its decision loop there.
NAMES[19]='worker_steal_decision'
def create_profiles(workers,scheduler_blocks,combined=False,physical_workers=None,scheduler_offset=None):
    worker=SmProfiler(physical_workers if physical_workers is not None else workers,1,65536)
    physical_schedulers = (scheduler_offset+ scheduler_blocks) if scheduler_offset is not None else (scheduler_blocks+(workers if combined else 0))
    scheduler=SmProfiler(physical_schedulers,4,32768)
    scheduler._team24_block_offset = scheduler_offset if scheduler_offset is not None else (workers if combined else 0)
    for profile in [worker,scheduler]:
        for k,v in NAMES.items():
            name = 'worker_local_dependency_poll' if profile is worker and k == 7 else v
            if profile is scheduler:
                name = {8:'hierarchical_admission',9:'scheduler_lent_to_compute',10:'lending_epoch_bound_wait'}.get(k,name)
            profile.register_event(k, name)
    pointers=torch.tensor([worker.get_buffer_ptr(),scheduler.get_buffer_ptr()],dtype=torch.uint64,device='cuda')
    return worker,scheduler,pointers

def snapshot_profiles(profiles):
    """Capture public buffers to CPU after timing; decode after all trials."""
    import copy
    snapshots=[]
    for profile in profiles[:2]:
        item=copy.copy(profile)
        item._buffer=profile.get_buffer().cpu()
        snapshots.append(item)
    return snapshots

def export_profiles(profiles,stem,full_json=True):
    records=[];diagnostics={}
    for role,profile in zip(['worker','scheduler'],profiles[:2]):
        # Check the public device buffer against the documented header/layout.
        # The library itself is unchanged; reject overflow rather than silently
        # accepting its export's capped counter count.
        import numpy as np
        raw=profile.get_buffer().cpu().numpy().view(np.uint8)
        n=profile.num_blocks*profile.num_groups
        counters=raw[16:16+4*n].view(np.uint32)
        cap=profile.max_events_per_group
        if (counters>cap).any():raise RuntimeError(f'{role} profiler overflow: {counters.max()} > {cap}')
        active_start=16+((4*n+7)//8)*8
        active=raw[active_start:active_start+4*n*32].view(np.uint32)
        if active.any():raise RuntimeError(f'{role} has unclosed profiler ranges')
        if full_json: profile.export(stem+'.'+role+'.json')  # official JSON export, preserved
        events=profile._parse_events()       # official decoder, no format changes
        diagnostics[role]={'num_blocks':profile.num_blocks,'num_groups':profile.num_groups,'max_events':cap,'largest_counter':int(counters.max()),'events':len(events),'sm_ids':sorted({e.sm_id for e in events})}
        for e in events:
            if e.st_timestamp_ns<=0 or (e.event_type==0 and e.en_timestamp_ns<e.st_timestamp_ns):
                raise RuntimeError(f'invalid event: {role} {e}')
            records.append({'actor':role,'sm_id':e.sm_id,'block_id':e.block_id-getattr(profile, '_team24_block_offset', 0),'warp_group':e.group_idx,'event_id':e.event_id,'event_no':e.event_no,'name':profile.event_names[e.event_no],'event_type':e.event_type,'start_ns':e.st_timestamp_ns,'end_ns':e.en_timestamp_ns if e.event_type==0 else e.st_timestamp_ns,'duration_ns':e.en_timestamp_ns-e.st_timestamp_ns if e.event_type==0 else 0})
    records.sort(key=lambda r:r['start_ns'])
    with open(stem+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    if not full_json:
        Path(stem+'.validation.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
        print('ASSIGNED_SM_PROFILER_EXPORT',json.dumps(diagnostics),flush=True)
        return
    origin=min(r['start_ns'] for r in records);trace=[]
    for r in records:
        common={'name':r['name'],'pid':r['sm_id'],'tid':f"{r['actor']}_block_{r['block_id']}_warp_{r['warp_group']}",'cat':r['actor'],'args':{'event_id':r['event_id'],'event_no':r['event_no']}}
        if r['event_type']==0:
            trace += [dict(common,ph='B',ts=(r['start_ns']-origin)/1000),dict(common,ph='E',ts=(r['end_ns']-origin)/1000)]
        else:trace.append(dict(common,ph='i',s='t',ts=(r['start_ns']-origin)/1000))
    Path(stem+'.combined.json').write_text(json.dumps({'traceEvents':trace,'displayTimeUnit':'ns','metadata':{'source':'unmodified leepoly/sm-profiler CUDA API and Python decoder','common_globaltimer_origin_ns':origin,'actors':diagnostics}}))
    Path(stem+'.validation.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    print('ASSIGNED_SM_PROFILER_EXPORT',json.dumps(diagnostics),flush=True)

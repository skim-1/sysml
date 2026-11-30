"""Verify actual data/guard edges cannot require unpublished later chunks."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,sys

graphs_dir=Path(sys.argv[1]);out=Path(sys.argv[2])
graphs=[json.loads((graphs_dir/f'task_graph_rank{r}.json').read_text()) for r in range(4)]
N=len(graphs[0]['all_tasks']);assert all(len(g['all_tasks'])==N for g in graphs)
invalid=0x7ffffffffffffffe;producers=defaultdict(list)
for rank,g in enumerate(graphs):
    for tid,t in enumerate(g['all_tasks'][1:],1):
        if t['trigger_event']!=invalid:producers[t['trigger_event']].append((rank,tid))
for event,group in producers.items():
    rank=(event>>32)&65535;index=event&0xffffffff
    assert len(group)==graphs[rank]['all_events'][index]['num_triggers']
edges=[];guards=0
for rank,g in enumerate(graphs):
    writers={}
    for tid,t in enumerate(g['all_tasks'][1:],1):
        deps=[]
        if tid>=2 and t['dependent_event']!=invalid:deps.append(t['dependent_event'])
        if t['task_type']==107:
            inp=t['inputs'][0];deps.append(writers[inp['base_ptr'],inp['offset']]);guards+=1
        for event in deps:
            for source_rank,source_id in producers[event]:
                assert source_id<tid,(rank,tid,source_rank,source_id,'not ascending')
                edges.append((source_rank,source_id,rank,tid))
        if t['task_type']!=301:
            for tensor in t['outputs'] or []:writers[tensor['base_ptr'],tensor['offset']]=t['trigger_event']
counts={}
for rows in [4,16,64]:
    width=rows*104
    for source_rank,source_id,rank,tid in edges:
        frontier=min(N,2+((tid-2)//width+1)*width)
        assert source_id<frontier
    counts[str(rows)]=len(edges)
result=dict(tasks_per_rank=N,rank_count=4,checked_dependency_edges=len(edges),
    local_reduction_guards=guards,edges_checked_by_chunk_rows=counts,
    graph_sha256=[hashlib.sha256(json.dumps(g,sort_keys=True,separators=(',',':')).encode()).hexdigest() for g in graphs],
    all_edges_ascending=True,all_required_producers_in_published_prefix=True,
    argument='All borrowers share the same logical row frontiers. Data/guard producers precede their consumers; FIFO edges within an epoch also ascend task IDs. A chunk contains every earlier task, so no consumer needs a later unpublished prefix. Earlier phases complete before a borrowed worker advances.',
    limits=['Applies to this captured four-rank full-graph launch with 104 workers and no remote scheduler queues.',
            'The actual emitted graph must match this graph exactly. This is not a CUDA memory-order or arithmetic proof.',
            'Termination, phase endpoints and asynchronous cursor restoration are checked separately.'])
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

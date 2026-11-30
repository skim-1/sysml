"""Apply an offline descriptor permutation to an unchanged FIFO cached binary.

MPK's existing construct_task_graph reads descriptors from the JSON during host
initialization. No new code, table lookup or scan runs inside the GPU kernel.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os

p=argparse.ArgumentParser()
p.add_argument('reference');p.add_argument('output');p.add_argument('search')
p.add_argument('--identity',action='store_true');args=p.parse_args()
reference=Path(args.reference).resolve();output=Path(args.output).resolve()
search=Path(args.search).resolve()
maps=json.loads((search/'best-maps.json').read_text())
audit=json.loads((search/'model-audit.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fingerprint(g):return hashlib.sha256(json.dumps(g,sort_keys=True,separators=(',',':')).encode()).hexdigest()
output.mkdir(exist_ok=False)
records=[]
for r in range(4):
    original=reference/f'task_graph_rank{r}.json'
    graph=json.loads(original.read_text());n=len(graph['all_tasks'])
    assert fingerprint(graph)==audit['graph_sha256'][r],(r,'training graph mismatch')
    mapping=list(range(n)) if args.identity else maps[r]
    assert sorted(mapping)==list(range(n)) and mapping[:2]==[0,1] and mapping[-1]==n-1
    allowed={}
    for stage in audit['stages']:
        if stage['rank']==r:
            for t in range(stage['lo'],stage['hi']):allowed[t]=(stage['lo'],stage['hi'])
    for pos,tid in enumerate(mapping):
        assert (allowed.get(pos)==allowed.get(tid)) and (pos in allowed or pos==tid)
    # Only one broad launch range is supported; permutation retains membership.
    launch=[e for e in graph['all_events'] if e['event_type']==903]
    assert len(launch)==1 and launch[0]['first_task_id']==2 and launch[0]['last_task_id']==n
    new=dict(graph,all_tasks=[graph['all_tasks'][tid] for tid in mapping])
    dest=output/original.name;dest.write_text(json.dumps(new,separators=(',',':'))+'\n')
    metadata=json.loads((reference/f'kernel_metadata_rank{r}.json').read_text())
    assert metadata['num_workers']==100 and metadata['num_local_schedulers']==32
    assert metadata['runtime_policy']=='fifo' and metadata.get('communication_buffers')==2
    metadata['compiled_schedule']={'mode':'identity' if args.identity else 'stage_hillclimb',
                                   'original_graph_sha256':fingerprint(graph),
                                   'scheduled_graph_sha256':fingerprint(new)}
    (output/f'kernel_metadata_rank{r}.json').write_text(json.dumps(metadata,indent=2)+'\n')
    records.append(dict(rank=r,new_slot_to_original_task=mapping,moved_slots=sum(i!=t for i,t in enumerate(mapping)),
                        original_graph_sha256=fingerprint(graph),scheduled_graph_sha256=fingerprint(new)))
for src in reference.iterdir():
    if not src.is_file() or (output/src.name).exists():continue
    if src.suffix=='.so' or src.suffix=='.cu':(output/src.name).symlink_to(src.resolve())
libraries=[dict(name=f.name,source=str(f.resolve()),sha256=sha(f)) for f in output.glob('*.so')]
assert len(libraries)==4
manifest=dict(mode='identity' if args.identity else 'stage_hillclimb',
              original_compiled_directory=str(reference),training_search=str(search),
              runtime='Existing FIFO binary; descriptors permuted once during host JSON loading',
              math_and_runtime_libraries_unchanged=True,libraries=libraries,ranks=records,
              search_result=json.loads((search/'result.json').read_text()))
(output/'compiled-schedule.json').write_text(json.dumps(manifest,separators=(',',':'))+'\n')
print('Prepared',output,'moved slots',[r['moved_slots'] for r in records],'; identical FIFO libraries')

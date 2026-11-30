"""Potential same-sector overlap of recorded local signaling ISSUE ranges.
No inference of atomic completion/visibility or hardware contention is made.
"""
from pathlib import Path
from collections import Counter
import heapq,json,sys,numpy as np
source=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True);rows=[]
for rank in range(4):
 graph=json.loads((source/'compiled'/f'task_graph_rank{rank}.json').read_text());events=np.array([t['trigger_event'] for t in graph['all_tasks'][2:]],dtype=np.uint64)
 valid=(events!=0x7ffffffffffffffe)&((events&0x1e00000000000000)==0)&(((events>>32)&0xffff)==rank)
 logical=(events&0xffffffff).astype(np.int64)
 with np.load(source/f'task-timings-rank{rank}.npz') as z:
  starts=z['timing'][4,:,2:][:,valid].reshape(-1);ends=z['timing'][5,:,2:][:,valid].reshape(-1);ids=np.tile(logical[valid],z['passes'].item())
 positive=ends>starts;starts=starts[positive];ends=ends[positive];ids=ids[positive]
 for offset in [0,8,16,24]:
  same_counter=None
  for mode in [0,1]:
   physical=ids if mode==0 else (ids&~255)|((ids&15)<<4)|((ids>>4)&15)
   sectors=(physical*8+offset)//32;order=np.lexsort((starts,sectors));heap=[];active=Counter();last=-1;total=distinct=0
   for i in order:
    sector=int(sectors[i]);a=int(starts[i]);b=int(ends[i]);event=int(ids[i])
    if sector!=last:heap=[];active=Counter();last=sector
    while heap and heap[0][0]<=a:
     _,e=heapq.heappop(heap);active[e]-=1
    total+=len(heap);distinct+=len(heap)-active[event]
    heapq.heappush(heap,(b,event));active[event]+=1
   same=total-distinct
   if same_counter is None:same_counter=same
   else:assert same==same_counter
   row=dict(rank=rank,base_offset_within_32B_sector=offset,layout='contiguous' if mode==0 else 'transpose16x16',positive_issue_intervals=len(ids),same_event_overlapping_pairs=same,different_event_same_sector_overlapping_pairs=distinct)
   rows.append(row);print(row,flush=True)
(out/'counter-overlap-audit.json').write_text(json.dumps(dict(source=str(source),rows=rows,limits=['Recorded timer ranges indicate issue intervals,not proven atomic execution/commit/visibility.','Sector co-residency plus temporal overlap doesnot prove hardware contention or recoverable latency.','GPUbaseaddress was not recorded;allfourpossible8byte-aligned offsets within32bytes are evaluated.','Padding32or128bytes maps distinct logical counters to distinct32byte sectors for anysuchbaseoffset,but cannot remove contention among producers of the SAMEevent.','Instrumented fixedworkload only;end-to-end benefit needs fresh uninstrumented comparisons.']),indent=2)+'\n')

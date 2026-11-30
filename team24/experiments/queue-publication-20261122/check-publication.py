"""CPU publication invariants, not a CUDA memory-ordering proof."""
import random,json
from pathlib import Path
rng=random.Random(24);results=[]
for batch in [1,4,16]:
 queues=[[] for _ in range(100)];tails=[0]*100;read=[0]*100;observed=[[] for _ in range(100)];writes=0
 for epoch in range(1,18):
  # BEGIN must be visible immediately, before dependent graph publication.
  w=epoch%100;queues[w].append((epoch,1));tails[w]=len(queues[w]);writes+=1
  assert tails[w]>read[w]
  for task in range(2,29948):
   w=(task+epoch)%100;queues[w].append((epoch,task));end=len(queues[w])
   if end%batch==0:tails[w]=end;writes+=1
   if rng.randrange(10)==0:
    take=min(16,tails[w]-read[w]);observed[w]+=queues[w][read[w]:read[w]+take];read[w]+=take
   assert read[w]<=tails[w]<=len(queues[w])
  for w in range(100):
   if batch>1:tails[w]=len(queues[w]);writes+=1
   observed[w]+=queues[w][read[w]:tails[w]];read[w]=tails[w]
   assert observed[w]==queues[w]
 for w in range(100):
  queues[w].append((18,0));tails[w]=len(queues[w]);observed[w]+=queues[w][read[w]:tails[w]];assert observed[w]==queues[w]
 results.append({'batch':batch,'published_updates':writes,'exact_fifo':True,'partial_event_flush':True,'immediate_control_and_termination':True})
Path(__file__).with_name('cpu-publication-checks.json').write_text(json.dumps({'cpu_only':True,'results':results},indent=2)+'\n')
print('PASS: FIFO publication, control visibility and partial-batch flushing:',results)

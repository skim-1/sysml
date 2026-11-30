import json
from pathlib import Path
from collections import Counter,defaultdict
G=[json.loads(Path(f'outputs/trace-attribution-20261109/graphs/four-long-task_graph_{r}.json').read_text()) for r in range(4)]
INVALID=0x7ffffffffffffffe; prod=Counter(t['trigger_event'] for g in G for t in g['all_tasks'][1:]); tracked={};nextwriter={}
for r,g in enumerate(G):
 for base in ['attn_proj_out','mlp_out']:
  ids=[i for i,t in enumerate(g['all_tasks']) if t['task_type']==301 and t['inputs'][0]['base_ptr']==base and t['inputs'][0]['offset']==0][:3]
  for i in ids:tracked[r,i]=len(tracked)
  nextwriter[r,base]=next(i for i,t in enumerate(g['all_tasks']) if i>max(ids) and any(o['base_ptr']==base and o['offset']==0 for o in t['outputs']))

def partition(n,k,s):q,rem=divmod(n,k);a=(q+1)*s if s<rem else q*s+rem;return a,a+q+(s<rem)
worker={}
for r,g in enumerate(G):
 N=len(g['all_tasks']);W=96;S=48
 for sid in range(S):
  a,b=partition(W,S,sid);nxt=a
  if sid==0:nxt=a if a==b-1 else a+1
  for row in range((N-2+W-1)//W):
   for j in range(a,b):
    i=2+row*W+j
    if i>=N:continue
    worker[r,i]=nxt;nxt=a if nxt==b-1 else nxt+1
for fifo in [False,True]:
 masks=defaultdict(int);cnt=Counter();last=defaultdict(int);witness=[]
 for i in range(2,len(G[0]['all_tasks'])):
  for r,g in enumerate(G):
   t=g['all_tasks'][i];d=t['dependent_event'];s=t['trigger_event'];m=0 if d==INVALID else masks[d]
   if d!=INVALID:assert cnt[d]==prod[d],(r,i,d,cnt[d],prod[d])
   if fifo:m|=last[r,worker[r,i]]
   for (rr,base),wi in nextwriter.items():
    if (rr,wi)==(r,i):
     missing=[sid for (sr,sid),bit in tracked.items() if sr==r and G[r]['all_tasks'][sid]['inputs'][0]['base_ptr']==base and not(m>>bit&1)]
     witness.append((r,base,i,missing))
   if (r,i) in tracked:m|=1<<tracked[r,i]
   masks[s]|=m;cnt[s]+=1
   if fifo:last[r,worker[r,i]]=m
 print('fifo',fifo,'source WAR:',witness)

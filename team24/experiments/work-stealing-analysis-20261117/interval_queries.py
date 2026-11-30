"""Vector interval queries with a brute-force test oracle.
All intervals are half-open and all timestamps are integer nanoseconds.
"""
import numpy as np

class Availability:
 def __init__(self, starts, ends):
  self.order=np.argsort(starts,kind='stable');self.start=np.asarray(starts,dtype=np.int64)[self.order];self.end=np.asarray(ends,dtype=np.int64)[self.order]
  assert len(self.start)>0 and np.all(self.end>self.start)
  self.duration=self.end-self.start;n=len(self.start)
  self.prefix_end=np.maximum.accumulate(self.end)
  self.prefix_index=np.maximum.accumulate(np.where(self.end==self.prefix_end,np.arange(n),0)).astype(np.int32)
  self.logs=np.zeros(n+1,dtype=np.uint8);self.logs[1:]=np.frexp(np.arange(1,n+1,dtype=np.float64))[1]-1
  self.values=[self.duration];self.indices=[np.arange(n,dtype=np.int32)]
  step=1
  while 2*step<=n:
   length=n-2*step+1;left=self.values[-1][:length];right=self.values[-1][step:step+length];take=left>=right
   self.values.append(np.maximum(left,right));self.indices.append(np.where(take,self.indices[-1][:length],self.indices[-1][step:step+length]));step*=2
 def range_best(self,left,right):
  left=np.asarray(left);right=np.asarray(right);span=right-left+1
  value=np.zeros(len(span),dtype=np.int64);idx=np.full(len(span),-1,dtype=np.int32);valid=span>0
  for k in np.unique(self.logs[span[valid]]):
   mask=valid&(self.logs[np.maximum(span,0)]==k);l=left[mask];r=right[mask]-(1<<int(k))+1
   a=self.values[k][l];b=self.values[k][r];take=a>=b
   value[mask]=np.maximum(a,b);idx[mask]=np.where(take,self.indices[k][l],self.indices[k][r])
  return value,idx
 def fit(self, earliest, latest, required):
  """Exists availability interval supporting start s in [earliest,latest]
  and continuous capacity [s,s+required]? Return a witness interval index.
  required can extend beyond latest: latest bounds START, not completion.
  """
  a=np.asarray(earliest,dtype=np.int64);b=np.asarray(latest,dtype=np.int64);need=np.broadcast_to(np.asarray(required,dtype=np.int64),a.shape)
  k=np.searchsorted(self.start,a,side='right')-1
  prefix=(k>=0)&(self.prefix_end[np.maximum(k,0)]>=a+need)
  right=np.searchsorted(self.start,b,side='right')-1
  value,index=self.range_best(k+1,right)
  later=value>=need
  ok=(a<=b)&(need>0)&(prefix|later)
  witness=np.where(prefix,self.prefix_index[np.maximum(k,0)],index)
  witness=np.where(ok,witness,-1)
  return ok,witness
 def maximum_overlap(self,starts,ends):
  a=np.asarray(starts,dtype=np.int64);b=np.asarray(ends,dtype=np.int64);low=np.zeros(len(a),dtype=np.int64);high=b-a+1
  while np.any(high-low>1):
   mid=(low+high)//2;active=high-low>1
   ok,_=self.fit(a,b-mid,mid)
   low=np.where(active&ok,mid,low);high=np.where(active&~ok,mid,high)
  return low

def union_intervals(starts,ends):
 if not len(starts):return np.empty((0,2),dtype=np.int64)
 order=np.argsort(starts,kind='stable');out=[]
 for a,b in zip(np.asarray(starts)[order],np.asarray(ends)[order]):
  a,b=int(a),int(b)
  if a>=b:continue
  if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
  else:out.append([a,b])
 return np.array(out,dtype=np.int64)

def intersection_total(a,b):
 i=j=total=0
 while i<len(a) and j<len(b):
  total+=max(0,min(int(a[i,1]),int(b[j,1]))-max(int(a[i,0]),int(b[j,0])))
  if a[i,1]<=b[j,1]:i+=1
  else:j+=1
 return total

if __name__=='__main__':
 rng=np.random.default_rng(24)
 for trial in range(150):
  starts=rng.integers(0,1000,size=100);ends=starts+rng.integers(1,200,size=100)
  q=Availability(starts,ends);a=rng.integers(0,1200,size=80);b=a+rng.integers(0,100,size=80);need=rng.integers(1,250,size=80)
  found,witness=q.fit(a,b,need)
  for i in range(len(a)):
   brute=any(max(int(a[i]),int(s))<=b[i] and max(int(a[i]),int(s))+need[i]<=e for s,e in zip(starts,ends))
   assert bool(found[i])==brute
   if found[i]:
    j=witness[i];s=max(int(a[i]),int(q.start[j]));assert s<=b[i] and s+need[i]<=q.end[j]
  overlap=q.maximum_overlap(a,b)
  brute=np.array([max((max(0,min(int(y),int(e))-max(int(x),int(s))) for s,e in zip(starts,ends)),default=0) for x,y in zip(a,b)])
  assert np.array_equal(overlap,brute)
 # A steal may finish after the victim would claim the task, as long as the
 # helper has capacity. Do not incorrectly require completion by latest start.
 q=Availability([0],[100]);ok,_=q.fit(np.array([5]),np.array([6]),np.array([50]));assert ok[0]
 print('PASS: 12000 interval queries and overlap checks; execution may extend beyond claim deadline')

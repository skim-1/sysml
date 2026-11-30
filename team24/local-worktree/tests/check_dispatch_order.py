"""CPU tests for precomputed ordering; no CUDA or Mirage import required."""
import importlib.util
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'python/mirage/mpk/dispatch_order.py'
s=importlib.util.spec_from_file_location('dispatch_order',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
I=m.INVALID
# Rank 0 task 3 unlocks an expensive remote consumer. Its immediate duration
# is smaller than unrelated task 2, but its remaining dependency chain is longer.
g=[{'tasks':[(I,0,0),(I,0,0),(I,0,20),(I,1,10),(I,2,5)],'triggers':[1,1,1]},
   {'tasks':[(I,0,0),(I,0,0),(I,1<<32,1),(I,(1<<32)|1,1),(1,(1<<32)|2,100)],'triggers':[1,1,1]}]
a,audit=m.build_orders(g,1);assert a[0][2:]==[3,2,4];assert audit['weighted_chain_bound_ns']==110
control,_=m.build_orders(g,1,priority=False);assert control==[list(range(5))]*2
for workers in [1,2,3,8]:
 maps,audit=m.build_orders(g,workers)
 for order in maps:
  assert sorted(order)==list(range(5));assert all((s-2)%workers==(t-2)%workers for s,t in enumerate(order[2:],2))
# Remote cycle is rejected, rather than producing a deadlocking FIFO order.
g[0]['tasks'][3]=((1<<32)|2,1,10)
try:m.build_orders(g,1)
except ValueError as e:assert 'cycle' in str(e)
else:raise AssertionError('cycle accepted')
g[0]['tasks'][3]=(I,1,10);g[1]['triggers'][2]=2
try:m.build_orders(g,1)
except ValueError as e:assert 'producers' in str(e)
else:raise AssertionError('missing producer accepted')
print('PASS: remote-chain priority, identity control, fixed ownership, remote-cycle and missing-producer rejection')
# A high-weight reduction must not overtake an earlier send when guarded.
g=[{'tasks':[(I,0,0),(I,0,0),(I,0,0),(I,1,1000),(I,2,5)],'triggers':[1,1,1],'types':[0,10,301,107,120]},
   {'tasks':[(I,0,0),(I,0,0),(I,1<<32,1),(I,(1<<32)|1,1),(0,(1<<32)|2,100)],'triggers':[1,1,1],'types':[0,10,120,120,107]}]
raw,_=m.build_orders(g,1);assert raw[0].index(3)<raw[0].index(2)
for guard in ['subsequence','anchors']:
 fixed,audit=m.build_orders(g,1,communication_guard=guard)
 assert fixed[0].index(2)<fixed[0].index(3)
 assert audit['communication_guard_edges']>0
# Guarding communication does not disable useful reordering of independent
# compute tasks: task 3 unlocks a longer remote chain than task 2.
g[0]['tasks'][2]=(I,0,20);g[0]['tasks'][3]=(I,1,10);g[0]['types']=[0,10,120,120,107]
g[1]['tasks'][4]=(1,(1<<32)|2,100)
for guard in ['subsequence','anchors']:
 fixed,_=m.build_orders(g,1,communication_guard=guard)
 assert fixed[0].index(3)<fixed[0].index(2)
print('PASS: communication inversion prevented; independent compute reordering remains enabled')

"""Isolated opt-in role refactor. No task math, IDs or assignment changes."""
from pathlib import Path
import os
import sys

root = Path(sys.argv[1]); changes = {}
def one(s, a, b):
    assert s.count(a) == 1, (a, s.count(a))
    return s.replace(a, b, 1)
p = root / 'include/mirage/persistent_kernel/persistent_kernel.cuh'; s = p.read_text()
s = one(s, '#include "dynamic_roles.cuh"', '''#include "dynamic_roles.cuh"
#ifdef MPK_UNIFIED_LENDING
#ifndef MPK_EXPLICIT_WORKER_STATE
#error "Unified lending requires dynamic_state and explicit worker state"
#endif
#include "unified_lending.cuh"
#endif''')
a = '''  if (scheduler_block < 0) {
    SM_W_START(0);'''
b = '''#ifdef MPK_UNIFIED_LENDING
  int permanent = scheduler_blocks - MPK_LENDING_BLOCKS;
  if (scheduler_block >= 0 && scheduler_block < permanent) {
    execute_scheduler(config, -(SCHEDULERS_PER_BLOCK * base_workers));
    return;
  }
  __shared__ UnifiedLendingShared lending_state;
  bool lender = scheduler_block >= permanent;
  int borrowed = lender ? base_workers + scheduler_block - permanent : -1;
  if (lender) init_unified_lending(config, scheduler_block, lending_state);
  while (true) {
    unsigned long long stop_at = ~0ull;
    if (lender) {
      if (!dispatch_unified_lending_epoch(config, scheduler_block, borrowed, lending_state)) return;
      stop_at = lending_state.end_position;
      if (threadIdx.x == 0) SM_S_START(9);
    }
    SM_W_START(0);
    execute_worker(config, worker_state, borrowed, stop_at);
    SM_W_END(0);
    if (!lender) return;
    __syncthreads();
    if (threadIdx.x == 0) SM_S_END(9);
    __syncthreads();
  }
#else
  if (scheduler_block < 0) {
    SM_W_START(0);'''
s = one(s, a, b)
s = one(s, '''    execute_scheduler(config, -(SCHEDULERS_PER_BLOCK * base_workers));
  }
#else
  if (blockIdx.x < config.num_workers)''', '''    execute_scheduler(config, -(SCHEDULERS_PER_BLOCK * base_workers));
  }
#endif // MPK_UNIFIED_LENDING
#else
  if (blockIdx.x < config.num_workers)''')
changes[p] = s
p = root / 'python/mirage/mpk/persistent_kernel.py'; s = p.read_text()
s = one(s, 'def _local_reduce_ready_enabled():', '''def _unified_lending():
    setting = os.environ.get("MPK_UNIFIED_LENDING", "0")
    if setting not in ("0", "1"):
        raise ValueError("MPK_UNIFIED_LENDING must be 0 or 1")
    enabled = setting == "1"
    if enabled and os.environ.get("MPK_RUNTIME_POLICY", "fifo") != "dynamic_state":
        raise ValueError("Unified lending requires dynamic_state")
    return enabled


def _local_reduce_ready_enabled():''')
s = one(s, '        *runtime_defines[runtime_policy],', '''        *runtime_defines[runtime_policy],
        *(["-DMPK_UNIFIED_LENDING"] if _unified_lending() else []),''')
s = one(s, '            "local_reduce_ready": _local_reduce_ready_enabled(),', '''            "local_reduce_ready": _local_reduce_ready_enabled(),
            "unified_lending": _unified_lending(),''')
s = one(s, '        errors = []\n', '''        errors = []
        if saved.get("unified_lending", False) != _unified_lending():
            errors.append("unified_lending: compiled role implementation mismatch")
''')
changes[p] = s
changes[root / 'include/mirage/persistent_kernel/unified_lending.cuh'] = Path(__file__).with_name('unified_lending.cuh').read_text()
for p, text in changes.items():
    temporary = p.with_name(p.name + '.unified-tmp'); temporary.write_text(text); os.replace(temporary, p)
print('Opt-in unified worker call site and phase-scoped lending state installed:', root)

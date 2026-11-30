"""Prelaunched FIFO completion fast path. Counters remain release atomics.
Validate exact supported event topology; never skip bitmap publication.
"""
from pathlib import Path
import os,sys
r=Path(sys.argv[1]);changes={}
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
p=r/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
a='''        EventCounter count = atom_add_release_gpu_u64(
            &config.all_event_counters[event_index], 1);'''
b='''#ifdef MPK_FAST_EMPTY_SIGNALS
        if (event_index != 1 && event_index != static_cast<size_t>(config.num_events-1)) {
          // Prelaunched tasks only need counter visibility; no enqueue follows.
          atom_add_release_gpu_u64(&config.all_event_counters[event_index], 1);
        } else {
#endif
        EventCounter count = atom_add_release_gpu_u64(
            &config.all_event_counters[event_index], 1);''';s=one(s,a,b)
a='''        }
      } else {
        // Case 2: trigger a nvshmem event''';b='''        }
#ifdef MPK_FAST_EMPTY_SIGNALS
        }
#endif
      } else {
        // Case 2: trigger a nvshmem event''';s=one(s,a,b)
a='''  std::vector<TaskDesc> all_tasks;
  for (auto const &ft : all_fulltasks) {''';b='''#ifdef MPK_FAST_EMPTY_SIGNALS
#if MPK_QUEUE_POLICY != 0 || !defined(MODE_OFFLINE)
#error "Completion fast path requires prelaunched offline FIFO tasks"
#endif
  if (npes < 2 || total_num_requests != 1 || num_remote_schedulers != 0 ||
      all_events.size() < 3 || all_events[0].event_type != EVENT_TERMINATION ||
      all_events[1].event_type != EVENT_LAUNCH_DEPENDENT_TASKS ||
      all_events.back().event_type != EVENT_END_OF_TASK_GRAPH)
    throw std::invalid_argument("completion fast path encountered unsupported graph controls");
  for (size_t event = 2; event+1 < all_events.size(); ++event)
    if (all_events[event].event_type != EVENT_EMPTY)
      throw std::invalid_argument("completion fast path requires empty prelaunched events");
#endif
  std::vector<TaskDesc> all_tasks;
  for (auto const &ft : all_fulltasks) {''';s=one(s,a,b);changes[p]=s
p=r/'python/mirage/mpk/persistent_kernel.py';s=p.read_text();s=one(s,'def _skip_ready_sleep():','''def _fast_empty_signals():
    setting = os.environ.get("MPK_FAST_EMPTY_SIGNALS", "0")
    if setting not in ("0", "1"):
        raise ValueError("MPK_FAST_EMPTY_SIGNALS must be 0 or 1")
    return setting == "1"


def _skip_ready_sleep():''');s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        *(["-DMPK_FAST_EMPTY_SIGNALS"] if _fast_empty_signals() else []),''');s=one(s,'            "skip_ready_sleep": _skip_ready_sleep(),','''            "skip_ready_sleep": _skip_ready_sleep(),
            "fast_empty_signals": _fast_empty_signals(),''');s=one(s,'        errors = []\n','''        errors = []
        if saved.get("fast_empty_signals", False) != _fast_empty_signals():
            errors.append("fast_empty_signals: compiled completion protocol mismatch")
''');changes[p]=s
for p,s in changes.items():
 tmp=p.with_name(p.name+'.signals-tmp');tmp.write_text(s);os.replace(tmp,p)
print('Validated prelaunch completion fast path installed:',r)

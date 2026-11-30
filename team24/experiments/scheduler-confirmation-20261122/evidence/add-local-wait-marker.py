"""Call-site marker only; assigned SM-profiler library remains unmodified.
Event7 is unused by FIFO policies; never use with ready-scanning policies.
"""
from pathlib import Path
import os,sys
r=Path(sys.argv[1]);p=r/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
a='''      if (task_desc->task_type == TASK_REDUCE) {
        EventId local_event =''';b='''      if (task_desc->task_type == TASK_REDUCE) {
#if MPK_QUEUE_POLICY == 0
        SM_W_START(7);
#endif
        EventId local_event =''';assert s.count(a)==1;s=s.replace(a,b,1)
a='''        while (ld_acquire_sys_u64(&config.all_event_counters[local_index]) < needed)
          __nanosleep(10);
      }''';b='''        while (ld_acquire_sys_u64(&config.all_event_counters[local_index]) < needed)
          __nanosleep(10);
#if MPK_QUEUE_POLICY == 0
        SM_W_END(7);
#endif
      }''';assert s.count(a)==1;s=s.replace(a,b,1);tmp=p.with_name(p.name+'.marker-tmp');tmp.write_text(s);os.replace(tmp,p)
p=r/'demo/qwen3/assigned_sm_adapter.py';s=p.read_text().replace("'worker_ready_bitmap_selection'","'worker_local_dependency_poll'");tmp=p.with_name(p.name+'.marker-tmp');tmp.write_text(s);os.replace(tmp,p)
print('Added local-wait marker7 for FIFO; assigned library unchanged')

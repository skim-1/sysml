from pathlib import Path
p=Path('work/mirage/include/mirage/persistent_kernel/profiler.h');s=p.read_text()
s=s.replace('  uint64_t *profiler_write_ptr;', '  uint64_t *profiler_write_limit;                                              \\\n  uint64_t *profiler_write_ptr;')
s=s.replace('  profiler_write_ptr =                                                         \\\n      profiler_buffer + 1', '  profiler_write_limit = nullptr;                                              \\\n  profiler_write_ptr =                                                         \\\n      profiler_buffer + 1',1)
s=s.replace('  profiler_write_ptr = (buffer) + 1 + (lane);', '  /* Team 24 demo allocates exactly 2M uint64 entries; last is overflow. */   \\\n  profiler_write_limit = (buffer) + 2 * 1024 * 1024 - 1;                       \\\n  profiler_write_ptr = (buffer) + 1 + (lane);')
s=s.replace('    *profiler_write_ptr = entry.raw;', '    if (profiler_write_limit == nullptr ||                                   \\\n        profiler_write_ptr < profiler_write_limit) {                         \\\n      *profiler_write_ptr = entry.raw;                                       \\\n    } else {                                                                \\\n      atomicExch(reinterpret_cast<unsigned long long *>(profiler_write_limit), \\\n                 1ULL);                                                     \\\n    }')
# Correct the unused instant macro to advance rather than overwrite its record.
s=s.replace('  }                                                                            \\\n  __threadfence_block();\n\n} // namespace tb','    profiler_write_ptr += profiler_write_stride;                              \\\n  }                                                                            \\\n  __threadfence_block();\n\n' + '''// Metadata records use event IDs 490..492; their payload is not a timestamp.
#define PROFILER_TASK_METADATA(kind, value)                                    \\
  if (profiler_write_thread_predicate) {                                       \\
    entry.tag = tb::make_event_tag_instant(profiler_entry_tag_base, kind, 0);   \\
    entry.delta_time = static_cast<uint32_t>(value);                           \\
    if (profiler_write_ptr < profiler_write_limit) {                           \\
      *profiler_write_ptr = entry.raw;                                         \\
    } else {                                                                  \\
      atomicExch(reinterpret_cast<unsigned long long *>(profiler_write_limit), \\
                 1ULL);                                                       \\
    }                                                                         \\
    profiler_write_ptr += profiler_write_stride;                               \\
  }

} // namespace tb''')
p.write_text(s)
p=Path('work/mirage/include/mirage/persistent_kernel/persistent_kernel.cuh');s=p.read_text()
needle='    // Make sure task is ready before start execution\n'
assert needle in s
s=s.replace(needle,'''#ifdef MPK_ENABLE_PROFILING
    if (task_desc->task_type != TASK_TERMINATE) {
      PROFILER_TASK_METADATA(490, get_task_position_index(task_ids[queue_pos]));
      PROFILER_TASK_METADATA(491, get_task_iteration_num(task_ids[queue_pos]));
      PROFILER_TASK_METADATA(492, get_event_position_index(task_desc->dependent_event));
      // Includes polling and the following block barrier, even if already ready.
      PROFILER_EVENT_START(205, task_counter);
    }
#endif
'''+needle,1)
needle='''    // Successfully fetched a new task'''
pos=s.index('      PROFILER_EVENT_START(task_desc->task_type, task_counter);')
s=s[:pos]+s[pos:].replace('      PROFILER_EVENT_START(task_desc->task_type, task_counter);','      PROFILER_EVENT_END(205, task_counter);\n      PROFILER_EVENT_START(task_desc->task_type, task_counter);',1)
needle='''#ifdef MPK_ENABLE_PROFILING
          PROFILER_EVENT_START(TASK_SCHD_EVENTS, task_counter);'''
s=s.replace(needle,'''#ifdef MPK_ENABLE_PROFILING
          // Observed after the final completion-counter update, before enqueue.
          PROFILER_EVENT_INSTANT(206, task_counter);
          PROFILER_EVENT_START(TASK_SCHD_EVENTS, task_counter);''',1)
p.write_text(s)
p=Path('work/mirage/python/mirage/mpk/profiler_persistent.py');s=p.read_text()
s=s.replace('    204: "TASK_SCHD_PREPARE_BATCH",','    204: "TASK_SCHD_PREPARE_BATCH",\n    205: "TASK_DEPENDENCY_WAIT_AND_BARRIER",\n    206: "EVENT_READY_OBSERVED",')
s=s.replace('    profiler_buffer_host = profiler_buffer.cpu()','    profiler_buffer_host = profiler_buffer.cpu()\n    if len(profiler_buffer_host) == 2 * 1024 * 1024:\n        if int(profiler_buffer_host[-1]) != 0:\n            raise RuntimeError("Profiler buffer overflow flag set; discard trace")\n        profiler_buffer_host = profiler_buffer_host[:-1]')
s=s.replace('    rows = []\n','    rows = []\n    task_metadata = {}\n',1)
needle='''        key = (block_idx, group_idx, event_idx)
        name = event_name_list.get(event_idx, f"UNKNOWN_{event_idx}")'''
s=s.replace(needle,'''        lane = (block_idx, group_idx)
        metadata = task_metadata.setdefault(lane, {})
        if event_idx in (490, 491, 492):
            metadata[event_idx] = timestamp
            continue
        extra = (metadata.get(490, ""), metadata.get(491, ""), metadata.get(492, ""))
        key = (block_idx, group_idx, event_idx)
        name = event_name_list.get(event_idx, f"UNKNOWN_{event_idx}")''',1)
s=s.replace('                 begin_ts, timestamp, duration)','                 begin_ts, timestamp, duration) + extra',1)
s=s.replace('                 timestamp, timestamp, 0)','                 timestamp, timestamp, 0) + extra',1)
s=s.replace('            "event_no", "begin_ts", "end_ts", "duration_ns",','            "event_no", "begin_ts", "end_ts", "duration_ns",\n            "task_id", "task_iteration", "dependency_event_id",',1)
p.write_text(s)

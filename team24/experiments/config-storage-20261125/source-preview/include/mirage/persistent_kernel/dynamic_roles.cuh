#pragma once
// Full-CTA scheduler -> compute -> scheduler handoff. The first scheduler
// blocks stay resident in their scheduler role and own all control events.
__device__ __forceinline__ void execute_lending_scheduler(
    MpkRuntimeConfigArgument config, int scheduler_block, int base_workers
#ifdef MPK_EXPLICIT_WORKER_STATE
    , DynamicWorkerShared &worker_state
#endif
    ) {
  int warp = threadIdx.x / 32;
  bool active = threadIdx.x % 32 == 0 && warp < SCHEDULERS_PER_BLOCK;
  int sid = scheduler_block * SCHEDULERS_PER_BLOCK + warp;
  unsigned long long first = 0, last = 0;
  get_first_last_ids(config.num_workers, config.num_local_schedulers, sid, &first, &last);
  size_t next_worker = first;
  size_t cursor[2] = {0, 0}; // private termination and broadcast launches
  size_t queue_positions[MAX_WORKER_PER_SCHEDULER] = {};
  size_t iteration = 0;
  __shared__ int stop_flags[SCHEDULERS_PER_BLOCK];
  __shared__ unsigned long long current_epoch;
  __shared__ unsigned long long end_position;
  int permanent_schedulers = config.num_local_schedulers / SCHEDULERS_PER_BLOCK - MPK_LENDING_BLOCKS;
  int borrowed_worker = base_workers + scheduler_block - permanent_schedulers;
  while (true) {
    if (active) {
      SM_S_START(4);
      SM_S_START(5);
      int which = 0;
      int queues[2] = {sid, config.num_local_schedulers};
      while (true) {
        auto ready = ld_acquire_gpu_u64(&config.sched_queue_last_ready_event_id[queues[which]]);
        if (cursor[which] < ready) break;
        which ^= 1;
        __nanosleep(10);
      }
      SM_S_END(5);
      SM_S_START(6);
      EventId event_id = ld_relaxed_gpu_u64(&config.sched_queues[queues[which]][
          cursor[which] % config.per_sched_queue_len]);
      EventDesc e = config.all_events[event_id];
      stop_flags[warp] = is_termination_event(event_id, e) ? 1 : 0;
      if (stop_flags[warp]) {
        for (size_t worker = first; worker < last; ++worker) {
          size_t pos = queue_positions[worker-first]++;
          st_relaxed_gpu_u64(&config.worker_queues[worker][pos % config.per_worker_queue_len], 0);
          publish_worker_tail(config, worker, pos + 1, true);
        }
      } else {
        assert(which == 1 && e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS);
        ++iteration;
        assert(iteration < config.dynamic_epochs);
        for (size_t row = 0; row < (e.last_task_id-e.first_task_id+config.num_workers-1)/config.num_workers; ++row) {
          for (size_t j = first; j < last; ++j) {
            size_t task = e.first_task_id + row*config.num_workers+j;
            if (task >= e.last_task_id) continue;
            size_t pos = queue_positions[next_worker-first]++;
            assert(pos < ld_acquire_gpu_u64(&config.worker_queue_last_ready_task_id[next_worker]) + config.per_worker_queue_len);
            st_relaxed_gpu_u64(&config.worker_queues[next_worker][pos % config.per_worker_queue_len],
                               compute_task_id(iteration, task));
            publish_worker_tail(config, next_worker, pos + 1, false);
            next_worker = next_worker == last-1 ? first : next_worker+1;
          }
        }
#if defined(MPK_QUEUE_PUBLISH_BATCH) && MPK_QUEUE_PUBLISH_BATCH > 1
        for (size_t worker = first; worker < last; ++worker)
          publish_worker_tail(config, worker, queue_positions[worker-first], true);
#endif
        for (size_t worker = first; worker < last; ++worker)
          st_release_gpu_u64(&config.dynamic_epoch_ends[iteration*config.num_workers+worker],
                             queue_positions[worker-first]);
        if (warp == 0) current_epoch = iteration;
      }
      ++cursor[which];
      SM_S_END(6);
      SM_S_END(4);
    }
    __syncthreads();
    assert(stop_flags[0] == stop_flags[1] && stop_flags[0] == stop_flags[2] && stop_flags[0] == stop_flags[3]);
    if (stop_flags[0]) return;
    if (threadIdx.x == 0) {
      SM_S_START(10);
      do {
        end_position = ld_acquire_gpu_u64(&config.dynamic_epoch_ends[
            current_epoch*config.num_workers+borrowed_worker]);
        if (end_position == 0) __nanosleep(10);
      } while (end_position == 0);
      SM_S_END(10);
      SM_S_START(9);
    }
    __syncthreads();
    SM_W_START(0);
    execute_worker(config,
#ifdef MPK_EXPLICIT_WORKER_STATE
                   worker_state,
#endif
                   borrowed_worker, end_position);
    SM_W_END(0);
    __syncthreads();
    if (threadIdx.x == 0) SM_S_END(9);
    __syncthreads();
  }
}

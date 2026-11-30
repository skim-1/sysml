// Cooperative FIFO dispatch. Only the restricted offline event graph is enabled.
#pragma once
#include "cooperative_dispatch_math.h"
#if MPK_COOPERATIVE_DISPATCH < 32 || MPK_COOPERATIVE_DISPATCH > 256 || MPK_COOPERATIVE_DISPATCH % 32
#error "Dispatch chunk must be a multiple of 32 in [32,256]"
#endif
#if MPK_DISPATCH_WRITERS != 1 && MPK_DISPATCH_WRITERS != 32
#error "Dispatch writer count must be 1 or 32"
#endif
__device__ __forceinline__ void execute_scheduler(RuntimeConfig config, int offset) {
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  if (warp >= SCHEDULERS_PER_BLOCK) return;
  const int sched_id = blockIdx.x * SCHEDULERS_PER_BLOCK + warp + offset;
  const int num_schedulers = config.num_local_schedulers;
  unsigned long long first_worker, last_worker;
  get_first_last_ids(config.num_workers, num_schedulers, sched_id,
                     &first_worker, &last_worker);
  const int owned = static_cast<int>(last_worker - first_worker);
  if (lane == 0) assert(owned > 0 && owned <= MAX_WORKER_PER_SCHEDULER);
  size_t cur[2] = {0,0}, last[2] = {0,0};
  size_t queue_pos[MAX_WORKER_PER_SCHEDULER] = {};
  size_t iteration_num = 0;
  int next_worker = first_worker;
  int queue_idx = 0;
  SM_S_START(4);
  while (true) {
    SM_S_START(5);
    EventId event_id = 0;
    int event_type = EVENT_INVALID;
    TaskId first_task = 0, last_task = 0;
    if (lane == 0) {
      while (cur[queue_idx] == last[queue_idx]) {
        int q = queue_idx == 0 ? sched_id : num_schedulers;
        last[queue_idx] = ld_acquire_gpu_u64(&config.sched_queue_last_ready_event_id[q]);
        if (cur[queue_idx] < last[queue_idx]) break;
        queue_idx = 1 - queue_idx;
        __nanosleep(10);
      }
      SM_S_END(5);
      SM_S_START(6);
      assert(cur[queue_idx] + config.per_sched_queue_len > last[queue_idx]);
      int q = queue_idx == 0 ? sched_id : num_schedulers;
      event_id = ld_relaxed_gpu_u64(&config.sched_queues[q][cur[queue_idx] % config.per_sched_queue_len]);
      EventDesc e = config.all_events[event_id];
      event_type = e.event_type; first_task = e.first_task_id; last_task = e.last_task_id;
    }
    event_id = __shfl_sync(mask, event_id, 0);
    event_type = __shfl_sync(mask, event_type, 0);
    first_task = __shfl_sync(mask, first_task, 0);
    last_task = __shfl_sync(mask, last_task, 0);
    if (event_id == 0) {
      if (lane == 0) {
        for (int w = first_worker; w < last_worker; ++w) {
          size_t pos = queue_pos[w-first_worker]++;
          st_relaxed_gpu_u64(&config.worker_queues[w][pos % config.per_worker_queue_len], 0);
          publish_worker_tail(config,w,pos+1,true);
        }
      }
      __syncwarp(mask);
      SM_S_END(6);SM_S_END(4);return;
    }
    if (event_type == EVENT_END_OF_TASK_GRAPH) {
      SM_S_START(7);
      if (lane == 0) {
        if (!prepare_next_batch(config)) {
          terminate_schedulers(config);
        } else {
          size_t pos = queue_pos[next_worker-first_worker]++;
          st_relaxed_gpu_u64(&config.worker_queues[next_worker][pos % config.per_worker_queue_len],
                            compute_task_id(iteration_num+1,1));
          publish_worker_tail(config,next_worker,pos+1,true);
#ifndef MPK_STABLE_ROOT_ASSIGNMENT
          next_worker = next_worker == last_worker-1 ? first_worker : next_worker+1;
#endif
        }
      }
      __syncwarp(mask);
      SM_S_END(7);
    } else {
      // All non-control scheduled events must be whole-graph broadcasts.
      assert(event_type == EVENT_LAUNCH_DEPENDENT_TASKS);
      ++iteration_num;
      const auto n = last_task - first_task;
      const auto total = mpk_dispatch::count(n,config.num_workers,first_worker,owned);
      const int cursor = __shfl_sync(mask,next_worker-static_cast<int>(first_worker),0);
      unsigned long long bases[MAX_WORKER_PER_SCHEDULER];
      for (int w=0;w<owned;++w) bases[w]=__shfl_sync(mask,static_cast<unsigned long long>(queue_pos[w]),0);
      for (unsigned long long start=0;start<total;start+=MPK_COOPERATIVE_DISPATCH) {
        auto end = start + MPK_COOPERATIVE_DISPATCH;
        if (end>total) end=total;
#if MPK_DISPATCH_WRITERS == 1
        if (lane == 0) {
          for (auto ordinal=start;ordinal<end;++ordinal) {
#else
        {
          for (auto ordinal=start+lane;ordinal<end;ordinal+=32) {
#endif
            const int local_worker=(ordinal+cursor)%owned;
            const auto first=mpk_dispatch::first_ordinal(local_worker,cursor,owned);
            const auto pos=bases[local_worker]+(ordinal-first)/owned;
            const auto task=first_task+mpk_dispatch::position(ordinal,config.num_workers,first_worker,owned);
            st_relaxed_gpu_u64(&config.worker_queues[first_worker+local_worker][pos%config.per_worker_queue_len],
                              compute_task_id(iteration_num,task));
          }
          // Publish from lane 0 only after every writing lane's stores finish.
          __threadfence();
        }
        __syncwarp(mask);
        if (lane==0) {
          for (int w=0;w<owned;++w) {
            const auto first=mpk_dispatch::first_ordinal(w,cursor,owned);
            const auto before=mpk_dispatch::produced(start,first,owned);
            const auto after=mpk_dispatch::produced(end,first,owned);
            if (after>before)
              st_release_gpu_u64(&config.worker_queue_last_ready_task_id[first_worker+w],bases[w]+after);
          }
        }
        __syncwarp(mask);
      }
      if (lane==0) {
        for(int w=0;w<owned;++w)
          queue_pos[w]=bases[w]+mpk_dispatch::produced(total,mpk_dispatch::first_ordinal(w,cursor,owned),owned);
        next_worker=first_worker+(cursor+total)%owned;
#ifdef MPK_DYNAMIC_ROLES
#ifndef MPK_SKIP_UNUSED_EPOCH_WORK
        assert(iteration_num<config.dynamic_epochs);
        for(int w=0;w<owned;++w)
          st_release_gpu_u64(&config.dynamic_epoch_ends[iteration_num*config.num_workers+first_worker+w],queue_pos[w]);
#endif
#endif
      }
      __syncwarp(mask);
    }
    if (lane==0) ++cur[queue_idx];
    __syncwarp(mask);
    SM_S_END(6);
  }
}

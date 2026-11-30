#pragma once
// Each published endpoint is immutable for one (epoch, chunk, worker).
// Store endpoint+1: zero means unpublished, including for an empty last chunk.
#if MPK_LEND_CHUNK_ROWS < 1
#error "Chunked lending requires a positive row count"
#endif
struct UnifiedLendingShared {
  size_t cursor[SCHEDULERS_PER_BLOCK][2];
  size_t queue_positions[SCHEDULERS_PER_BLOCK][MAX_WORKER_PER_SCHEDULER];
  size_t next_worker[SCHEDULERS_PER_BLOCK];
  size_t iteration[SCHEDULERS_PER_BLOCK];
  size_t first_task[SCHEDULERS_PER_BLOCK], last_task[SCHEDULERS_PER_BLOCK];
  size_t next_row[SCHEDULERS_PER_BLOCK], total_rows[SCHEDULERS_PER_BLOCK];
  int stop_flags[SCHEDULERS_PER_BLOCK];
  unsigned long long current_epoch, current_chunk, end_position;
};

__device__ __forceinline__ void init_unified_lending(
    RuntimeConfig const &config, int scheduler_block,
    UnifiedLendingShared &state) {
  int warp = threadIdx.x / 32;
  if (threadIdx.x % 32 == 0 && warp < SCHEDULERS_PER_BLOCK) {
    unsigned long long first = 0, last = 0;
    get_first_last_ids(config.num_workers, config.num_local_schedulers,
                      scheduler_block*SCHEDULERS_PER_BLOCK+warp, &first, &last);
    state.next_worker[warp] = first;
    state.iteration[warp] = 0;
    state.cursor[warp][0] = state.cursor[warp][1] = 0;
    state.next_row[warp] = state.total_rows[warp] = 0;
    state.first_task[warp] = state.last_task[warp] = 0;
    state.stop_flags[warp] = 0;
    for (int i=0; i<MAX_WORKER_PER_SCHEDULER; ++i)
      state.queue_positions[warp][i] = 0;
  }
  __syncthreads();
}

__device__ __forceinline__ bool dispatch_unified_lending_epoch(
    RuntimeConfig const &config, int scheduler_block, int borrowed_worker,
    UnifiedLendingShared &state) {
  int warp = threadIdx.x / 32;
  if (threadIdx.x % 32 == 0 && warp < SCHEDULERS_PER_BLOCK) {
    int sid = scheduler_block*SCHEDULERS_PER_BLOCK+warp;
    unsigned long long first=0, last=0;
    get_first_last_ids(config.num_workers, config.num_local_schedulers, sid, &first, &last);
    size_t next_worker = state.next_worker[warp];
    size_t cursor[2] = {state.cursor[warp][0], state.cursor[warp][1]};
    size_t positions[MAX_WORKER_PER_SCHEDULER];
    for (int i=0; i<MAX_WORKER_PER_SCHEDULER; ++i)
      positions[i] = state.queue_positions[warp][i];
    size_t iteration = state.iteration[warp];
    size_t row = state.next_row[warp], rows = state.total_rows[warp];
    size_t task_first=state.first_task[warp], task_last=state.last_task[warp];
    SM_S_START(4);
    if (row == rows) {
      SM_S_START(5);
      int which=0, queues[2]={sid, config.num_local_schedulers};
      while (true) {
        auto ready=ld_acquire_gpu_u64(&config.sched_queue_last_ready_event_id[queues[which]]);
        if (cursor[which]<ready) break;
        which^=1; __nanosleep(10);
      }
      SM_S_END(5);
      SM_S_START(6);
      EventId event_id=ld_relaxed_gpu_u64(
          &config.sched_queues[queues[which]][cursor[which]%config.per_sched_queue_len]);
      EventDesc event=config.all_events[event_id];
      state.stop_flags[warp]=is_termination_event(event_id,event)?1:0;
      ++cursor[which];
      if (state.stop_flags[warp]) {
        for (size_t worker=first; worker<last; ++worker) {
          size_t pos=positions[worker-first]++;
          st_relaxed_gpu_u64(&config.worker_queues[worker][pos%config.per_worker_queue_len],0);
          atom_add_release_gpu_u64(&config.worker_queue_last_ready_task_id[worker],1);
        }
      } else {
        assert(which==1 && event.event_type==EVENT_LAUNCH_DEPENDENT_TASKS);
        ++iteration; assert(iteration<config.dynamic_epochs);
        task_first=event.first_task_id; task_last=event.last_task_id;
        rows=(task_last-task_first+config.num_workers-1)/config.num_workers;
        assert(rows>0);
        row=0;
        assert((rows+MPK_LEND_CHUNK_ROWS-1)/MPK_LEND_CHUNK_ROWS<=config.dynamic_chunks_per_epoch);
      }
    } else {
      // Resume a partially dispatched launch without consuming another event.
      SM_S_START(6);
    }
    if (!state.stop_flags[warp]) {
      size_t chunk=row/MPK_LEND_CHUNK_ROWS;
      size_t end=row+MPK_LEND_CHUNK_ROWS;
      if (end>rows) end=rows;
      for (; row<end; ++row) {
        for (size_t j=first; j<last; ++j) {
          size_t task=task_first+row*config.num_workers+j;
          if (task>=task_last) continue;
          size_t pos=positions[next_worker-first]++;
          assert(pos<ld_acquire_gpu_u64(&config.worker_queue_last_ready_task_id[next_worker])+config.per_worker_queue_len);
          st_relaxed_gpu_u64(&config.worker_queues[next_worker][pos%config.per_worker_queue_len],
                             compute_task_id(iteration,task));
          atom_add_release_gpu_u64(&config.worker_queue_last_ready_task_id[next_worker],1);
          next_worker=next_worker==last-1?first:next_worker+1;
        }
      }
      for (size_t worker=first; worker<last; ++worker) {
        size_t offset=(iteration*config.dynamic_chunks_per_epoch+chunk)*config.num_workers+worker;
        st_release_gpu_u64(&config.dynamic_chunk_ends[offset],positions[worker-first]+1);
        if (row==rows)
          st_release_gpu_u64(&config.dynamic_epoch_ends[iteration*config.num_workers+worker],positions[worker-first]);
      }
      if (warp==0) {state.current_epoch=iteration; state.current_chunk=chunk;}
    }
    state.next_worker[warp]=next_worker;
    state.iteration[warp]=iteration;
    state.cursor[warp][0]=cursor[0]; state.cursor[warp][1]=cursor[1];
    state.next_row[warp]=row; state.total_rows[warp]=rows;
    state.first_task[warp]=task_first; state.last_task[warp]=task_last;
    for (int i=0; i<MAX_WORKER_PER_SCHEDULER; ++i)
      state.queue_positions[warp][i]=positions[i];
    SM_S_END(6); SM_S_END(4);
  }
  __syncthreads();
  assert(state.stop_flags[0]==state.stop_flags[1] && state.stop_flags[0]==state.stop_flags[2] && state.stop_flags[0]==state.stop_flags[3]);
  if (state.stop_flags[0]) return false;
  if (threadIdx.x==0) {
    SM_S_START(10);
    size_t offset=(state.current_epoch*config.dynamic_chunks_per_epoch+state.current_chunk)*config.num_workers+borrowed_worker;
    unsigned long long encoded;
    do {
      encoded=ld_acquire_gpu_u64(&config.dynamic_chunk_ends[offset]);
      if (!encoded) __nanosleep(10);
    } while (!encoded);
    state.end_position=encoded-1;
    SM_S_END(10);
  }
  __syncthreads();
  return true;
}

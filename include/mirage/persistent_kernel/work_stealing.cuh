#pragma once
// Team 24: claim-based work stealing between MPK worker queues.
//
// MPK prelaunches every graph pass into per-worker FIFO queues. A worker whose
// queue head is not ready normally spins on that head's dependency counter.
// With MPK_WORK_STEALING, warp 0 of the blocked worker instead scans other
// workers' queues for a task that is (a) of a stealable compute type, (b)
// dependency-ready and (c) not yet claimed in this iteration, claims it with
// one atomicMax on a per-task claim word, and the whole block executes it.
// Owners claim each stealable task the same way before running it and skip
// tasks that were stolen. Ownership is decided only by the claim word, so a
// task runs exactly once per iteration no matter who reaches it first.
//
// Hierarchical variant (MPK_STEAL_GROUP < num_workers): victims are first
// searched inside the worker's own group of MPK_STEAL_GROUP workers; other
// groups are searched only after MPK_STEAL_REMOTE_AFTER consecutive empty
// in-group scans.
//
// Not stealable: graph-control tasks, communication/reduction tasks (their
// NVSHMEM ordering is owner-specific), argmax tasks, and any task whose
// dependency or trigger event is an NVSHMEM event.

#ifndef MPK_STEAL_WINDOW
#define MPK_STEAL_WINDOW 4 // queue slots examined per victim
#endif
#ifndef MPK_STEAL_GROUP
#define MPK_STEAL_GROUP 0 // 0 = flat: every worker on this GPU is a victim
#endif
#ifndef MPK_STEAL_REMOTE_AFTER
#define MPK_STEAL_REMOTE_AFTER 4
#endif
static_assert(MPK_STEAL_WINDOW > 0 && 32 % MPK_STEAL_WINDOW == 0,
              "MPK_STEAL_WINDOW must divide 32");

// Targeted stealing (MPK_STEAL_TARGETED): low-overhead variant.
//  - MPK_STEAL_TYPE_MASK: bit (type - 101) set = that task type is stealable.
//    Tasks of other types never pay the owner's claim atomic. Default: SiLU
//    only, the only type that passed Ravnoor's stealing-opportunity screen.
//  - MPK_STEAL_DELAY_CYCLES: a blocked head must wait this long before the
//    first scan (short waits never scan).
//  - MPK_STEAL_BACKOFF_{MIN,MAX}_CYCLES: exponential backoff between empty
//    scans.
//  - MPK_STEAL_MAX_PER_WAIT: steals allowed while one head stays blocked, so a
//    stealer cannot keep delaying its own task once it becomes ready.
//  - Counters live in registers and are written once at worker termination.
#ifdef MPK_STEAL_TARGETED
#ifndef MPK_STEAL_TYPE_MASK
#define MPK_STEAL_TYPE_MASK (1u << (118 - 101)) // TASK_SILU_MUL
#endif
#ifndef MPK_STEAL_DELAY_CYCLES
#define MPK_STEAL_DELAY_CYCLES 3000 // ~2 us at 1.41 GHz
#endif
#ifndef MPK_STEAL_BACKOFF_MIN_CYCLES
#define MPK_STEAL_BACKOFF_MIN_CYCLES 1500
#endif
#ifndef MPK_STEAL_BACKOFF_MAX_CYCLES
#define MPK_STEAL_BACKOFF_MAX_CYCLES 24000
#endif
#ifndef MPK_STEAL_MAX_PER_WAIT
#define MPK_STEAL_MAX_PER_WAIT 1
#endif
#endif

namespace team24_steal {

constexpr int VICTIMS_PER_SCAN = 32 / MPK_STEAL_WINDOW;
constexpr int ACTION_RUN_OWN = 0;
constexpr int ACTION_SKIP_OWN = 1;
constexpr int ACTION_RUN_STOLEN = 2;

__device__ __forceinline__ bool stealable_type(int t) {
#ifdef MPK_STEAL_TARGETED
  if (t < 101 || t > 121 ||
      ((static_cast<unsigned>(MPK_STEAL_TYPE_MASK) >> (t - 101)) & 1u) == 0)
    return false;
#endif
  switch (t) {
  case TASK_EMBEDDING:
  case TASK_RMS_NORM_LINEAR:
  case TASK_SILU_MUL_LINEAR_WITH_RESIDUAL:
  case TASK_LINEAR_WITH_RESIDUAL:
  case TASK_PAGED_ATTENTION_1:
  case TASK_SILU_MUL:
  case TASK_RMS_NORM:
  case TASK_LINEAR:
  case TASK_IDENTITY:
    return true;
  default:
    return false;
  }
}

__device__ __forceinline__ bool stealable(TaskDesc const &d,
                                          RuntimeConfig const &config) {
  if (!stealable_type(static_cast<int>(d.task_type))) return false;
  if (d.dependent_event != EVENT_INVALID_ID &&
      (is_nvshmem_event(d.dependent_event) ||
       get_event_gpu_id(d.dependent_event) != config.my_gpu_id))
    return false;
  if (d.trigger_event == EVENT_INVALID_ID ||
      is_nvshmem_event(d.trigger_event) ||
      get_event_gpu_id(d.trigger_event) != config.my_gpu_id)
    return false;
  return true;
}

// Non-blocking readiness test for a local dependency.
__device__ __forceinline__ bool local_ready(RuntimeConfig const &config,
                                            EventId event, TaskId tid) {
  if (event == EVENT_INVALID_ID) return true;
  size_t e = get_event_position_index(event);
  EventCounter needed =
      static_cast<EventCounter>(config.all_event_num_triggers[e]) *
      get_task_iteration_num(tid);
  return ld_acquire_gpu_u64(&config.all_event_counters[e]) >= needed;
}

// Non-blocking readiness test for the owner's own head, mirroring the waits
// the worker loop performs afterwards (which then return immediately).
__device__ __forceinline__ bool own_ready(RuntimeConfig const &config,
                                          TaskDesc const &d, TaskId tid) {
#ifdef MPK_LOCAL_REDUCE_READY
  if (d.task_type == TASK_REDUCE) {
    EventId local = config.local_reduce_dependencies[get_task_position_index(tid)];
    if (!local_ready(config, local, tid)) return false;
  }
#endif
  EventId event = d.dependent_event;
  if (event == EVENT_INVALID_ID) return true;
  if (is_nvshmem_event(event)) {
#if defined(USE_NVSHMEM)
    size_t e = get_event_position_index(event);
    EventCounter needed =
        static_cast<EventCounter>(config.all_event_num_triggers[e]) *
        get_task_iteration_num(tid);
    return nvshmem_signal_fetch(reinterpret_cast<uint64_t *>(
               &config.all_event_counters[e])) >= needed;
#else
    return true;
#endif
  }
  return local_ready(config, event, tid);
}

// Victim for this lane in scan number `scan`. Returns -1 for no victim.
__device__ __forceinline__ int pick_victim(RuntimeConfig const &config,
                                           int worker_id, unsigned scan,
                                           bool remote, int lane) {
  int n = config.num_workers;
  int slot = lane / MPK_STEAL_WINDOW;
#if MPK_STEAL_GROUP > 0
  int group_base = (worker_id / MPK_STEAL_GROUP) * MPK_STEAL_GROUP;
  int group_size = min(MPK_STEAL_GROUP, n - group_base);
  if (!remote) {
    if (group_size < 2) return -1;
    int k = (scan * VICTIMS_PER_SCAN + slot) % (group_size - 1);
    int v = group_base + ((worker_id - group_base) + 1 + k) % group_size;
    return v;
  }
  // Other groups only: offset past the own group.
  int others = n - group_size;
  if (others <= 0) return -1;
  int k = (scan * VICTIMS_PER_SCAN + slot) % others;
  int v = (group_base + group_size + k) % n;
  return v;
#else
  (void)remote;
  if (n < 2) return -1;
  int k = (scan * VICTIMS_PER_SCAN + slot) % (n - 1);
  return (worker_id + 1 + k) % n;
#endif
}

// Called by all 32 lanes of warp 0. Returns the claimed task id (uniform
// across the warp) or 0 if nothing was claimed.
__device__ __forceinline__ TaskId try_steal(RuntimeConfig const &config,
                                            int worker_id, unsigned scan,
                                            bool remote) {
  int lane = threadIdx.x & 31;
  int victim = pick_victim(config, worker_id, scan, remote, lane);
  TaskId tid = 0;
  bool candidate = false;
  if (victim >= 0 && victim != worker_id) {
    unsigned long long head = ld_relaxed_gpu_u64(&config.steal_head[victim]);
    unsigned long long tail =
        ld_acquire_gpu_u64(&config.worker_queue_last_ready_task_id[victim]);
    unsigned long long pos = head + (lane % MPK_STEAL_WINDOW);
    if (pos < tail && pos + config.per_worker_queue_len > tail) {
      tid = ld_relaxed_gpu_u64(
          &config.worker_queues[victim][pos % config.per_worker_queue_len]);
      if (tid != 0) {
        size_t idx = get_task_position_index(tid);
        unsigned long long iter = get_task_iteration_num(tid);
        TaskDesc const &d = config.all_tasks[idx];
        candidate = idx < static_cast<size_t>(config.num_tasks) &&
                    stealable(d, config) &&
                    ld_relaxed_gpu_u64(&config.task_claims[idx]) < iter &&
                    local_ready(config, d.dependent_event, tid);
      }
    }
  }
  unsigned mask = __ballot_sync(0xffffffffu, candidate);
  while (mask) {
    int leader = __ffs(mask) - 1;
    int won = 0;
    if (lane == leader) {
      size_t idx = get_task_position_index(tid);
      unsigned long long iter = get_task_iteration_num(tid);
      won = atomicMax(&config.task_claims[idx], iter) < iter;
    }
    won = __shfl_sync(0xffffffffu, won, leader);
    TaskId chosen = __shfl_sync(0xffffffffu, tid, leader);
    if (won) return chosen;
    mask &= mask - 1;
  }
  return 0;
}

} // namespace team24_steal

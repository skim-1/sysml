/* Copyright 2025 CMU
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "profiler.h"
#include "assigned_sm_hooks.cuh"
#include "tasks/common/copy_sm80.cuh"
#ifdef MPK_ENABLE_TMA
#include "tma.cuh"
#endif
#include "mpk_atoms.cuh"
#include "runtime_header.h"
#ifdef USE_NVSHMEM
#include <mpi.h>
#if defined(MIRAGE_GRACE_BLACKWELL)
// Blackwell: host-only headers (device allreduce in
// tasks/blackwell/allreduce.cuh). ORDER IS LOAD-BEARING — the device_host
// and device sub-headers depend on symbols declared by <nvshmem_host.h>.
// Letting clang-format reorder them causes silent bad codegen that
// manifests as an mbt>=32 decode hang.
// clang-format off
#include <nvshmem_host.h>
#include "device_host/nvshmem_types.h"
#include "device/nvshmemx_collective_launch_apis.h"
// clang-format on
#else
// Hopper/Ampere: full NVSHMEM includes
#include <nvshmem.h>
#include <nvshmemx.h>
#endif
#endif
#include <map>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(MIRAGE_GRACE_HOPPER)
#include "tasks/hopper/task_header.cuh"
#elif defined(MIRAGE_GRACE_BLACKWELL)
#include "tasks/blackwell/task_header.cuh"
#else
#include "tasks/ampere/task_header.cuh"
#endif

using bfloat16 = type::bfloat16_t;
using namespace mirage::runtime;
// Configurations for the MPK runtime
// #define MPK_MAX_NUM_BATCHED_REQUESTS 16
// #define MPK_MAX_NUM_BATCHED_TOKENS 64
// #define MPK_MAX_NUM_PAGES 1024
// #define MPK_PAGE_SIZE 64

// Caps attention's per-CTA buffer sizing by one request instead of the whole
// batch. Default = MPK_MAX_NUM_BATCHED_TOKENS, i.e. unchanged behavior.
#ifndef MPK_MAX_TOKENS_PER_REQUEST
#define MPK_MAX_TOKENS_PER_REQUEST MPK_MAX_NUM_BATCHED_TOKENS
#endif
static_assert(MPK_MAX_TOKENS_PER_REQUEST >= 1 &&
                  MPK_MAX_TOKENS_PER_REQUEST <= MPK_MAX_NUM_BATCHED_TOKENS,
              "MPK_MAX_TOKENS_PER_REQUEST must be in [1, MAX_NUM_BATCHED_TOKENS]");
// Room left for one request in a batch that already holds `num_tokens` rows.
#define MPK_TOKEN_ROOM(num_tokens)                                             \
  min(MPK_MAX_TOKENS_PER_REQUEST, MPK_MAX_NUM_BATCHED_TOKENS - (num_tokens))

#if defined(MIRAGE_GRACE_HOPPER)
#define WORKER_NUM_THREADS 256
#define SINGLE_KERNEL_NUM_THREADS 256
#elif defined(MIRAGE_GRACE_BLACKWELL)
#define WORKER_NUM_THREADS 256
#define SINGLE_KERNEL_NUM_THREADS 256
#else
#define WORKER_NUM_THREADS 128
#define SINGLE_KERNEL_NUM_THREADS 128
#endif
#define INIT_NUM_THREADS 128

#ifndef CUDA_CHECK
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr,                                                          \
              "CUDA error at %s:%d: %s\n",                                     \
              __FILE__,                                                        \
              __LINE__,                                                        \
              cudaGetErrorString(err));                                        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#endif

#ifdef USE_NVSHMEM
#ifndef NVSHMEM_CHECK
#define NVSHMEM_CHECK(stmt)                                                    \
  do {                                                                         \
    int result = (stmt);                                                       \
    if (NVSHMEMX_SUCCESS != result) {                                          \
      fprintf(stderr,                                                          \
              "[%s:%d] NVSHMEM failed with error %d\n",                        \
              __FILE__,                                                        \
              __LINE__,                                                        \
              result);                                                         \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)
#endif
#endif

// #define MPK_ENABLE_VERBOSE

__device__ __forceinline__ void
    _execute_task(TaskDesc const *task_desc,
                  RuntimeConfig const &runtime_config);

#ifndef MPK_RING_INDEX_MASK
#define MPK_RING_INDEX_MASK 0
#endif
#if MPK_RING_INDEX_MASK < 0 || MPK_RING_INDEX_MASK > 3
#error "Invalid ring index scope mask"
#endif
#include "queue_ring_index.h"
#include "static_worker_stream.h"
#if MPK_STATIC_STREAM_MODE>0
#if !defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0 || !defined(MPK_EXPLICIT_WORKER_STATE) || MPK_QUEUE_POLICY!=0 || defined(MPK_ZERO_STATIC_ENTRY) || !defined(MPK_STABLE_ROOT_ASSIGNMENT)
#error "Static stream experiment requires stable-root original zero-lending FIFO entry"
#endif
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM)
#error "Static stream experiment supports multi-GPU offline mode only"
#endif
#endif
#ifndef MPK_TRIGGER_METADATA_MODE
#define MPK_TRIGGER_METADATA_MODE 0
#endif
#if MPK_TRIGGER_METADATA_MODE<0 || MPK_TRIGGER_METADATA_MODE>4
#error "Invalid trigger metadata mode"
#endif
#if MPK_TRIGGER_METADATA_MODE==3 && !defined(MPK_SINGLE_PRODUCER_STORE)
#error "Cached-store mode needs the single-producer proof"
#endif
#if MPK_TRIGGER_METADATA_MODE!=0 && MPK_TRIGGER_METADATA_MODE!=3 && defined(MPK_SINGLE_PRODUCER_STORE)
#error "Only cached-store metadata mode may replace the atomic"
#endif
#if MPK_TRIGGER_METADATA_MODE!=0 && (!defined(MPK_IDENTITY_ZERO_SPLIT) && !defined(MPK_ALLOW_ZERO_LENDING))
#error "Metadata experiment requires zero-lending runtime"
#endif
#if defined(MPK_SINGLE_PRODUCER_STORE) || MPK_TRIGGER_METADATA_MODE==2
#include "single_store_proof.h"
static unsigned long long host_single_producer_store_count=0;
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM) || !defined(MPK_LOCAL_REDUCE_READY) || MPK_QUEUE_POLICY!=0 || defined(MPK_FAST_EMPTY_SIGNALS)
#error "Single-store experiment requires guarded offline multi-GPU FIFO"
#endif
#if defined(MPK_DYNAMIC_ROLES) && (!defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0)
#error "Single-store experiment requires zero borrowers"
#endif
#endif
__device__ __forceinline__ bool is_termination_event(size_t event_loc,
                                                     EventDesc e) {
  return (event_loc == 0);
}

__device__ __forceinline__ bool is_nvshmem_event(EventId event_id) {
  return (event_id & EVENT_NVSHMEM_TAG) > 0;
}

__device__ __forceinline__ size_t get_event_gpu_id(EventId event_id) {
  return ((event_id >> 32) & 0xffff);
}

__device__ __forceinline__ size_t get_event_position_index(EventId event_id) {
  return (event_id & 0xffffffff);
}

__device__ __forceinline__ size_t get_task_iteration_num(TaskId task_id) {
  return (task_id >> 32);
}

__device__ __forceinline__ size_t get_task_position_index(TaskId task_id) {
  return (task_id & 0xffffffff);
}

__device__ __forceinline__ TaskId compute_task_id(size_t iteration_num,
                                                  size_t position_index) {
  return ((iteration_num << 32) | position_index);
}

__global__ void init_kernel(RuntimeConfig config) {
  // Sets up device printf before the worker launch (avoids sm90 hang).
  if (gridDim.x != 1) {
    printf("[MPK] init_kernel expects a single block\n");
  }
  assert(gridDim.x == 1);
  assert(gridDim.y == 1);
  assert(gridDim.z == 1);
  // Only a single thread that initializes everything
  if (threadIdx.x == 0) {
    // initialize metadata
#if defined(MODE_OFFLINE) || defined(MODE_ONLINE) || defined(MODE_ONLINE_PINNED)
    for (int i = 0; i < config.total_num_requests; i++) {
      config.step[i] = 0;
    }
#if !defined(MODE_ONLINE_PINNED)
    *config.next_request_id = 0;
#endif
    for (int i = 0; i < MPK_MAX_NUM_BATCHED_REQUESTS; i++) {
      config.request_ids[i] = -1;
    }
    for (int i = 0; i < MPK_MAX_NUM_BATCHED_REQUESTS + 1; i++) {
      config.qo_indptr_buffer[i] = 0;
      for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
        config.paged_kv_indptr_buffer[g][i] = 0;
      }
    }
    // Page manager
    *config.page_queue_head = 0;
    *config.page_queue_tail = MPK_MAX_NUM_PAGES;
    for (int i = 0; i < MPK_MAX_NUM_PAGES; i++) {
      config.page_queue[i] = i;
    }
#if defined(MODE_ONLINE_PINNED)
    // Initialize GPU-private ring cursors (pinned_req_ready[] and
    // pinned_comp_ready[] are already zeroed by Python)
    *config.gpu_req_head = 0;
    *config.gpu_comp_tail = 0;
    // Initialize request_rids
    for (int i = 0; i < MPK_MAX_NUM_BATCHED_REQUESTS; i++) {
      config.request_rids[i] = -1;
    }
    // Initialize free row pool: push all batch-slots onto the stack
    *config.free_row_top = 0;
    for (int i = 0; i < MPK_MAX_NUM_BATCHED_REQUESTS; i++) {
      config.free_rows[(*config.free_row_top)++] = i;
    }
#endif
#endif
  }
}

__global__ void prepare_kernel(RuntimeConfig config,
                               int end_of_task_graph_event_pos) {
  // Initialize worker queue last task id
  // Each worker now maintains a local and a remote worker queue
  for (int i = blockIdx.x * blockDim.x + threadIdx.x;
       i < 2 * config.num_workers;
       i += blockDim.x * gridDim.x) {
    config.worker_queue_last_ready_task_id[i] = 0;
  }
  // Initialize scheduler queue last event id
  // We maintain one extra scheduler queue for the global scheduler
  int num_schedulers =
      config.num_local_schedulers + config.num_remote_schedulers;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_schedulers + 1;
       i += blockDim.x * gridDim.x) {
    config.sched_queue_last_ready_event_id[i] = 0;
    config.sched_queue_next_free_event_id[i] = 0;
  }
  // Initialize all event counters
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < config.num_events;
       i += blockDim.x * gridDim.x) {
    config.all_event_counters[i] = 0;
  }
#if MPK_QUEUE_POLICY == 3
  // Clear once per invocation, before either persistent stream is released.
  size_t bit_words = config.ready_words_per_epoch * config.ready_epochs;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bit_words;
       i += blockDim.x * gridDim.x) config.ready_event_bits[i] = 0;
#endif
#ifdef MPK_DYNAMIC_ROLES
#ifndef MPK_SKIP_UNUSED_EPOCH_WORK
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < config.dynamic_epochs * config.num_workers; i += blockDim.x * gridDim.x)
    config.dynamic_epoch_ends[i] = 0;
#ifdef MPK_LEND_CHUNK_ROWS
  for (size_t i=blockIdx.x*blockDim.x+threadIdx.x;
       i<static_cast<size_t>(config.dynamic_epochs)*config.dynamic_chunks_per_epoch*config.num_workers;
       i+=blockDim.x*gridDim.x)
    config.dynamic_chunk_ends[i]=0;
#endif
#endif // retain cursor/stat initialization, skip only unused epoch work
  for (int i = blockIdx.x * blockDim.x + threadIdx.x;
       i < config.num_workers; i += blockDim.x * gridDim.x) {
    config.dynamic_worker_read_pos[i] = 0;
    config.dynamic_role_stats[2*i] = 0;
    config.dynamic_role_stats[2*i+1] = 0;
  }
#endif
#ifdef MPK_HIERARCHICAL
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < config.num_gpus;
       i += blockDim.x * gridDim.x) config.hierarchy_arrivals[i] = 0;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *config.hierarchy_release = 0;
    config.hierarchy_stats[0] = config.hierarchy_stats[1] = 0;
  }
#endif
  // Send event to scheduler[0]
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    assert(config.all_events[end_of_task_graph_event_pos].event_type ==
           EVENT_END_OF_TASK_GRAPH);
    config.sched_queue_next_free_event_id[0] = 1;
    config.sched_queues[0][0] = end_of_task_graph_event_pos;
    config.sched_queue_last_ready_event_id[0] = 1;
  }
}

// Debug-only allocator event log: appends one (type, group, row, page_id)
// record. Only safe from single-threaded scheduler context. Types:
// 1 = page ALLOC, 2 = page FREE, 3 = scheduling-pass marker, 4 = a request
// moved batch slot (row -> page_id field).
#ifdef MPK_KV_EVENT_LOG
#define MPK_KV_LOG(t, g, r, p)                                                 \
  do {                                                                         \
    int _c = config.kv_event_log[0];                                           \
    if (4 * _c + 4 < MPK_KV_EVENT_LOG) {                                       \
      config.kv_event_log[4 * _c + 1] = (t);                                   \
      config.kv_event_log[4 * _c + 2] = (g);                                   \
      config.kv_event_log[4 * _c + 3] = (r);                                   \
      config.kv_event_log[4 * _c + 4] = (p);                                   \
      config.kv_event_log[0] = _c + 1;                                         \
    }                                                                          \
  } while (0)
#else
#define MPK_KV_LOG(t, g, r, p)
#endif

#define MPK_REQUIRE_FREE_PAGE(head, tail)                                      \
  do {                                                                         \
    if ((head) >= (tail)) {                                                    \
      printf("[MPK] KV page pool exhausted: raise the KV budget, raise the "   \
             "page size, or lower max_seq_length\n");                          \
      __trap();                                                                \
    }                                                                          \
  } while (0)

// Index of the oldest page a sliding-window group may still read, given a
// request whose next queries start at `step`.
__device__ __forceinline__ int
    first_live_page(int step, int window, int block_size) {
  if (window <= 0) {
    return 0;
  }
  int first_live_token = max(step - window + 1, 0);
  first_live_token =
      (first_live_token / MPK_KV_WINDOW_TILE) * MPK_KV_WINDOW_TILE;
  return first_live_token / block_size;
}

#ifdef MODE_OFFLINE
// TODO: parallelize this processing
__device__ __forceinline__ bool
    prepare_next_batch(RuntimeConfig const &config) {
  // Page indices snapshot in global memory (for in-place compaction)
  int page_queue_head = *config.page_queue_head;
  int page_queue_tail = *config.page_queue_tail;
  MPK_KV_LOG(3, -1, -1, -1); // iteration marker
  // Step 1: finalize previous batch
  for (int i = 0; i < MPK_MAX_NUM_BATCHED_REQUESTS; i++) {
    int16_t request_id = config.request_ids[i];
    if (request_id != -1) {
      // Step 1.1: move output_tokens to tokens
      int step = config.step[request_id];
      int qo_indptr = config.qo_indptr_buffer[i];
      int num_tokens = config.qo_indptr_buffer[i + 1] - qo_indptr;
      int prompt_len = config.prompt_length[request_id];
#ifdef MPK_SPEC_DECODE
      // Eagle3 / spec-decode path
      int step_advance;
      if (step >= prompt_len) {
        // Decode: step += accepted_count (eagle3_commit writes this; 0 means
        // commit hasn't run yet at first iter, fall back to 1 to make progress)
        step_advance = config.new_token_nums[request_id];
        if (step_advance < 1) {
          step_advance = 1;
        }
      } else {
        // Prefill: fall back to original semantics
        for (int j = 0; j < num_tokens; j++) {
          if (step + j + 1 >= prompt_len &&
              step + j + 1 < config.max_seq_length) {
            config.tokens[request_id * MPK_MAX_SEQ_LENGTH + step + j + 1] =
                config.output_tokens[qo_indptr + j];
          }
        }
        step_advance = num_tokens;
      }
      config.step[request_id] = step + step_advance;
#else
      for (int j = 0; j < num_tokens; j++) {
        if (step + j + 1 >= prompt_len &&
            step + j + 1 < config.max_seq_length) {
          config.tokens[request_id * MPK_MAX_SEQ_LENGTH + step + j + 1] =
              config.output_tokens[qo_indptr + j];
        }
      }
      config.step[request_id] = step + num_tokens;
      int step_advance = num_tokens;
#endif
// Offline profiling follows the same request completion rule as baseline.
#if defined(MPK_TEST_MODE)
      if (true)
#else
      if ((step + step_advance + 1 >= config.max_seq_length) ||
          ((config.tokens[request_id * MPK_MAX_SEQ_LENGTH + step +
                          step_advance] == config.eos_token_id) &&
           (step + step_advance >= prompt_len)))
#endif
      {
        // Request is done
        config.request_ids[i] = -1;
        // Free pages for ALL groups from the shared page_queue
        for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
          int kv_indptr_g = config.paged_kv_indptr_buffer[g][i];
          int num_pg = config.paged_kv_indptr_buffer[g][i + 1] - kv_indptr_g;
          for (int j = 0; j < num_pg; j++) {
            int page_id = config.paged_kv_indices_buffer[g][kv_indptr_g + j];
            // -1 marks a slot recycled mid-request; the id is already back
            // in the queue.
            if (page_id < 0) {
              continue;
            }
            MPK_KV_LOG(2, g, i, page_id);
            config.page_queue[page_queue_tail % MPK_MAX_NUM_PAGES] = page_id;
            page_queue_tail++;
          }
        }
      }
    }
  }

  // Step 2: snapshot kv_indices per group into global memory buffers (needed
  // for in-place compaction where destination may overlap source)
  for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
    int snap_count =
        config.paged_kv_indptr_buffer[g][MPK_MAX_NUM_BATCHED_REQUESTS];
    for (int i = 0; i < snap_count; i++) {
      config.paged_kv_indices_snapshot[g][i] =
          config.paged_kv_indices_buffer[g][i];
    }
  }

  // Step 3: prepare next batch
  int num_reqs = 0, num_tokens = 0;
  int num_pages_g[MPK_NUM_KV_GROUPS];
  for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
    num_pages_g[g] = 0;
  }
  for (int i = 0; i < MPK_MAX_NUM_BATCHED_REQUESTS; i++) {
    int16_t request_id = config.request_ids[i];
    if (request_id != -1) {
      if (num_reqs != i) {
        // An earlier slot's request finished, so this one moves down: every
        // per-request buffer is rewritten at `num_reqs` and still read at `i`.
        MPK_KV_LOG(4, -1, i, num_reqs);
      }
      config.request_ids[num_reqs] = request_id;
      config.qo_indptr_buffer[num_reqs] = num_tokens;
      int step = config.step[request_id];
      int num_new_tokens = config.prompt_length[request_id] - step;
      if (num_new_tokens > 0) {
        // Prefill requests
        num_new_tokens = min(num_new_tokens, MPK_TOKEN_ROOM(num_tokens));
      } else {
        // Decode requests
#ifdef MPK_SPEC_DECODE
        // Eagle3 / spec-decode: feed K+1 candidate tokens (1 bonus + K drafts)
        // per decode iter. mbt is compile-time set to K+1.
        num_new_tokens = MPK_TOKEN_ROOM(num_tokens);
#else
        num_new_tokens = min(1, MPK_TOKEN_ROOM(num_tokens));
#endif
      }
      // Move tokens to input_tokens
      for (int j = 0; j < num_new_tokens; j++) {
        config.input_tokens[num_tokens + j] =
            config.tokens[request_id * MPK_MAX_SEQ_LENGTH + step + j];
      }
      // Per-group page management
      for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
        int bs = config.kv_group_block_sizes[g];
        int kv_indptr_g = config.paged_kv_indptr_buffer[g][i];
        int num_old_pages_g =
            config.paged_kv_indptr_buffer[g][i + 1] - kv_indptr_g;
        config.paged_kv_indptr_buffer[g][num_reqs] = num_pages_g[g];
        int num_new_pages_g = (step + num_new_tokens + bs - 1) / bs;
        {
          int _lpl = (step + num_new_tokens) % bs;
          config.paged_kv_last_page_len_buffer[g][num_reqs] =
              (_lpl == 0) ? bs : _lpl;
        }
        for (int j = 0; j < num_old_pages_g; j++) {
          config.paged_kv_indices_buffer[g][num_pages_g[g] + j] =
              config.paged_kv_indices_snapshot[g][kv_indptr_g + j];
        }
        for (int j = num_old_pages_g; j < num_new_pages_g; j++) {
          MPK_REQUIRE_FREE_PAGE(page_queue_head, page_queue_tail);
          MPK_KV_LOG(1,
                     g,
                     num_reqs,
                     config.page_queue[page_queue_head % MPK_MAX_NUM_PAGES]);
          config.paged_kv_indices_buffer[g][num_pages_g[g] + j] =
              config.page_queue[page_queue_head % MPK_MAX_NUM_PAGES];
          page_queue_head++;
        }
#ifndef MPK_SPEC_DECODE
        // Sliding window: return the pages this request can no longer read.
        // The page-table span is kept and the slot poisoned with -1.
        {
          int first_live =
              first_live_page(step, config.kv_group_window_sizes[g], bs);
          for (int j = 0; j < first_live && j < num_new_pages_g; j++) {
            int page_id = config.paged_kv_indices_buffer[g][num_pages_g[g] + j];
            if (page_id < 0) {
              continue; // already recycled on an earlier step
            }
            MPK_KV_LOG(2, g, num_reqs, page_id);
            config.page_queue[page_queue_tail % MPK_MAX_NUM_PAGES] = page_id;
            page_queue_tail++;
            config.paged_kv_indices_buffer[g][num_pages_g[g] + j] = -1;
          }
        }
#endif
        num_pages_g[g] += num_new_pages_g;
      }
      num_tokens += num_new_tokens;
      num_reqs++;
    }
  }

  // Add new prefill requests until we reach capacity
  while (num_reqs < MPK_MAX_NUM_BATCHED_REQUESTS &&
         num_tokens < MPK_MAX_NUM_BATCHED_TOKENS) {
    int next_request_id = *config.next_request_id;
    if (next_request_id >= config.total_num_requests) {
      break;
    }
    config.request_ids[num_reqs] = next_request_id;
    config.qo_indptr_buffer[num_reqs] = num_tokens;
    // Prefill request
    int num_new_tokens = min(config.prompt_length[next_request_id],
                             MPK_TOKEN_ROOM(num_tokens));
    // Move tokens to input tokens
    for (int j = 0; j < num_new_tokens; j++) {
      config.input_tokens[num_tokens + j] =
          config.tokens[next_request_id * MPK_MAX_SEQ_LENGTH + j];
    }
    // Per-group page allocation for new prefill request
    for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
      int bs = config.kv_group_block_sizes[g];
      config.paged_kv_indptr_buffer[g][num_reqs] = num_pages_g[g];
      int num_new_pages_g = (num_new_tokens + bs - 1) / bs;
      {
        int _lpl = num_new_tokens % bs;
        config.paged_kv_last_page_len_buffer[g][num_reqs] =
            (_lpl == 0) ? bs : _lpl;
      }
      // A new request starts at pos 0, nothing has left a window yet.
      for (int j = 0; j < num_new_pages_g; j++) {
        MPK_REQUIRE_FREE_PAGE(page_queue_head, page_queue_tail);
        MPK_KV_LOG(1,
                   g,
                   num_reqs,
                   config.page_queue[page_queue_head % MPK_MAX_NUM_PAGES]);
        config.paged_kv_indices_buffer[g][num_pages_g[g] + j] =
            config.page_queue[page_queue_head % MPK_MAX_NUM_PAGES];
        page_queue_head++;
      }
      num_pages_g[g] += num_new_pages_g;
    }
    num_tokens += num_new_tokens;
    num_reqs++;
    *config.next_request_id = next_request_id + 1;
  }

  // Step 4: Update all unused request slots
  for (int i = num_reqs; i < MPK_MAX_NUM_BATCHED_REQUESTS; i++) {
    config.request_ids[i] = -1;
  }
  for (int i = num_reqs; i <= MPK_MAX_NUM_BATCHED_REQUESTS; i++) {
    config.qo_indptr_buffer[i] = num_tokens;
    for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
      config.paged_kv_indptr_buffer[g][i] = num_pages_g[g];
    }
  }

  // Step 5: update page head tail
  *config.page_queue_head = page_queue_head;
  *config.page_queue_tail = page_queue_tail;

  // printf("Next batch: steps[%d %d %d %d] num_active_tokens(%d)\n",
  //        config.step[0],
  //        config.step[1],
  //        config.step[2],
  //        config.step[3],
  //        config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS]);

  if (num_tokens == 0) {
    return false;
  } else {
    return true;
  }
}
#endif

#ifdef MODE_ONLINE
__device__ __forceinline__ bool
    prepare_next_batch(RuntimeConfig const &config) {
  int step = config.step[0];
#ifdef MPK_ENABLE_VERBOSE
  printf("step: %d, new_token_num(%p): %d, new_token_ids:\n",
         step,
         config.new_token_nums,
         config.new_token_nums[0]);
  for (int i = 0; i < config.new_token_nums[0]; i++) {
    printf("%lld ", config.tokens[step + 1 + i]);
  }
  printf("\n");
#endif
  config.step[0] = step + config.new_token_nums[0];

#ifdef MPK_ENABLE_PROFILING
  return false;
#else
  if ((step + 2 >= config.max_seq_length) ||
      (config.tokens[step + 1] == config.eos_token_id)) {
    return false;
  } else {
    return true;
  }
#endif
}
#endif

#ifdef MODE_ONLINE_PINNED
// prepare_next_batch for MODE_ONLINE_PINNED.
//
// CPU-GPU handshake via pinned (page-locked) ring buffers:
//   Request ring  — CPU writes {rid, prompt_len, initial_step} + inbox tokens,
//                   then sets ready=1. GPU consumes with ld.acquire.sys.
//   Completion ring — GPU writes {rid, final_step} then sets ready=1 with
//                     st.release.sys. CPU drains in a background thread.
//
// Scheduling: GPU maintains running_queue (active batch) and waiting_queue
// (pending requests). New ring entries go to waiting_queue first, then are
// admitted to running_queue when slots open. GPU manages a free row pool
// for the token buffer so request IDs (rid) can increment without bound.
//
// Lock-free power-of-2 rings: index = cursor & (MPK_PINNED_RING_CAPACITY - 1).
__device__ __forceinline__ bool
    prepare_next_batch(RuntimeConfig const &config) {
  // This scheduler stages the page table in STATIC shared memory, capped at
  // 48 KB per block, so groups x pages x 4 B is a hard ceiling on the pool.
  static_assert(
      MPK_NUM_KV_GROUPS * (long)MPK_MAX_NUM_PAGES * sizeof(int) <= 40 * 1024,
      "online_pinned scheduler: MPK_NUM_KV_GROUPS x "
      "MPK_MAX_NUM_PAGES exceeds its static shared-memory budget. "
      "Lower the KV budget, raise the page size (fewer, larger pages), "
      "or use the offline scheduler.");
  __shared__ int smem_kv_indices[MPK_NUM_KV_GROUPS][MPK_MAX_NUM_PAGES];
  int page_queue_head = *config.page_queue_head;
  int page_queue_tail = *config.page_queue_tail;
  int gpu_req_head = *config.gpu_req_head;
  int gpu_comp_tail = *config.gpu_comp_tail;
  int free_row_top = *config.free_row_top;
  int const ring_mask = MPK_PINNED_RING_CAPACITY - 1;

  // Reclaim rows only after the CPU has copied their completed output and
  // release-stored -1 to pinned_step. The owner mapping stays stable for the
  // full CPU read, so a completion can never refer to a reused row.
  for (int row = 0; row < MPK_MAX_NUM_BATCHED_REQUESTS; row++) {
    int32_t owner = ld_acquire_sys_i32(&config.pinned_rid_at_row[row]);
    int32_t progress = ld_acquire_sys_i32(&config.pinned_step[row]);
    if (owner >= 0 && progress == -1) {
      st_release_sys_i32(&config.pinned_rid_at_row[row], -1);
      config.free_rows[free_row_top++] = row;
    }
  }

  // ── Step 1: finalize previous batch ────────────────────────────────────────
  for (int i = 0; i < MPK_MAX_NUM_BATCHED_REQUESTS; i++) {
    int16_t row = config.request_ids[i];
    if (row == -1) {
      continue;
    }

    int step = config.step[row];
    int qo_indptr = config.qo_indptr_buffer[i];
    int num_tokens = config.qo_indptr_buffer[i + 1] - qo_indptr;
    int prompt_len = config.prompt_length[row];

    // Move output tokens into the token buffer.
    for (int j = 0; j < num_tokens; j++) {
      if (step + j + 1 >= prompt_len && step + j + 1 < config.max_seq_length) {
        config.tokens[row * MPK_MAX_SEQ_LENGTH + step + j + 1] =
            config.output_tokens[qo_indptr + j];
      }
    }
    config.step[row] = step + num_tokens;

    // Per-step notification: release store so that all token buffer
    // writes happen-before, guaranteeing CPU sees complete token data
    // when it observes the updated step.
    st_release_sys_i32(&config.pinned_step[row], (int32_t)(step + num_tokens));

#ifdef MPK_ENABLE_PROFILING
    bool done = true;
#else
    bool done = (step + num_tokens + 1 >= config.max_seq_length) ||
                ((config.tokens[row * MPK_MAX_SEQ_LENGTH + step + num_tokens] ==
                  config.eos_token_id) &&
                 (step + num_tokens >= prompt_len));
#endif

    if (done) {
      int rid = config.request_rids[i];

      // Write completion entry so CPU background thread can collect the
      // output. Reports the original rid (not the buffer row).
      int comp_slot = gpu_comp_tail & ring_mask;
      while (ld_acquire_sys_i32(&config.pinned_comp_ready[comp_slot]) != 0) {
        __nanosleep(100);
      }
      config.pinned_comp_request_id[comp_slot] = (int32_t)rid;
      config.pinned_comp_buffer_row[comp_slot] = (int32_t)row;
      config.pinned_comp_final_step[comp_slot] = (int32_t)(step + num_tokens);
      st_release_sys_i32(&config.pinned_comp_ready[comp_slot], 1);
      gpu_comp_tail++;

      // Retain the row and owner until the CPU acknowledges its completed
      // read through pinned_step[row] = -1.
      // Mark batch slot as empty.
      config.request_ids[i] = -1;
      config.request_rids[i] = -1;

      // Free pages back to the page queue (all groups share the same queue).
      for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
        int kv_indptr_g = config.paged_kv_indptr_buffer[g][i];
        int num_pg = config.paged_kv_indptr_buffer[g][i + 1] - kv_indptr_g;
        for (int j = 0; j < num_pg; j++) {
          config.page_queue[page_queue_tail % MPK_MAX_NUM_PAGES] =
              config.paged_kv_indices_buffer[g][kv_indptr_g + j];
          page_queue_tail++;
        }
      }
    }
  }

  // ── Step 2: snapshot current kv_indices per group to shared memory ─────────
  for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
    int snap_count =
        config.paged_kv_indptr_buffer[g][MPK_MAX_NUM_BATCHED_REQUESTS];
    for (int i = 0; i < snap_count; i++) {
      smem_kv_indices[g][i] = config.paged_kv_indices_buffer[g][i];
    }
  }

  // ── Step 3: compact active requests ────────────────────────────────────────
  int num_reqs = 0, num_tokens = 0;
  int num_pages_g[MPK_NUM_KV_GROUPS];
  for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
    num_pages_g[g] = 0;
  }

  for (int i = 0; i < MPK_MAX_NUM_BATCHED_REQUESTS; i++) {
    int16_t row = config.request_ids[i];
    if (row == -1) {
      continue;
    }

    config.request_ids[num_reqs] = row;
    config.request_rids[num_reqs] = config.request_rids[i];
    config.qo_indptr_buffer[num_reqs] = num_tokens;

    int step = config.step[row];
    int remaining = config.prompt_length[row] - step;
    int num_new_tokens;
    if (remaining > 0) {
      num_new_tokens = min(remaining, MPK_TOKEN_ROOM(num_tokens));
    } else {
      num_new_tokens = min(1, MPK_TOKEN_ROOM(num_tokens));
    }

    for (int j = 0; j < num_new_tokens; j++) {
      config.input_tokens[num_tokens + j] =
          config.tokens[row * MPK_MAX_SEQ_LENGTH + step + j];
    }

    for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
      int bs = config.kv_group_block_sizes[g];
      int kv_indptr_g = config.paged_kv_indptr_buffer[g][i];
      int num_old_pages_g =
          config.paged_kv_indptr_buffer[g][i + 1] - kv_indptr_g;
      config.paged_kv_indptr_buffer[g][num_reqs] = num_pages_g[g];
      int num_new_pages_g = (step + num_new_tokens + bs - 1) / bs;
      config.paged_kv_last_page_len_buffer[g][num_reqs] =
          (step + num_new_tokens) % bs;
      for (int j = 0; j < num_old_pages_g; j++) {
        config.paged_kv_indices_buffer[g][num_pages_g[g] + j] =
            smem_kv_indices[g][kv_indptr_g + j];
      }
      // NOTE: the online path does not recycle sliding-window pages yet
      for (int j = num_old_pages_g; j < num_new_pages_g; j++) {
        MPK_REQUIRE_FREE_PAGE(page_queue_head, page_queue_tail);
        config.paged_kv_indices_buffer[g][num_pages_g[g] + j] =
            config.page_queue[page_queue_head % MPK_MAX_NUM_PAGES];
        page_queue_head++;
      }
      num_pages_g[g] += num_new_pages_g;
    }

    num_tokens += num_new_tokens;
    num_reqs++;
  }

  // ── Step 4: drain request ring → directly admit to running batch ──────────
  // Each ring slot has its own independent inbox; entries that cannot be
  // admitted yet stay in the ring (ready=1) and will be retried next iteration.
  while (num_reqs < MPK_MAX_NUM_BATCHED_REQUESTS &&
         num_tokens < MPK_MAX_NUM_BATCHED_TOKENS && free_row_top > 0) {
    int req_slot = gpu_req_head & ring_mask;
    int32_t rdy = ld_acquire_sys_i32(&config.pinned_req_ready[req_slot]);
    if (rdy == 0) {
      break; // ring empty
    }

    int32_t new_rid = config.pinned_req_request_id[req_slot];
    int32_t prompt_len = config.pinned_req_prompt_len[req_slot];
    int32_t initial_step = config.pinned_req_initial_step[req_slot];

    // Pop a free buffer row and copy inbox tokens from this ring slot.
    int row = config.free_rows[--free_row_top];
    int inbox_base = req_slot * MPK_MAX_SEQ_LENGTH;
    for (int j = 0; j < prompt_len; j++) {
      config.tokens[row * MPK_MAX_SEQ_LENGTH + j] =
          config.pinned_inbox_tokens[inbox_base + j];
    }
    config.prompt_length[row] = prompt_len;
    config.step[row] = initial_step;
    // Reset progress before release-publishing the owner. An observer that
    // finds new_rid must not see progress or tokens from the prior lease.
    st_release_sys_i32(&config.pinned_step[row], initial_step);
    st_release_sys_i32(&config.pinned_rid_at_row[row], new_rid);

    // Clear the ring slot so CPU can reuse it.
    st_release_sys_i32(&config.pinned_req_ready[req_slot], 0);
    gpu_req_head++;

    // Fill batch slot.
    config.request_ids[num_reqs] = (int16_t)row;
    config.request_rids[num_reqs] = new_rid;
    config.qo_indptr_buffer[num_reqs] = num_tokens;

    int remaining = prompt_len - initial_step;
    int num_new_tokens =
        min(remaining > 0 ? remaining : 1, MPK_TOKEN_ROOM(num_tokens));

    for (int j = 0; j < num_new_tokens; j++) {
      config.input_tokens[num_tokens + j] =
          config.tokens[row * MPK_MAX_SEQ_LENGTH + initial_step + j];
    }

    for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
      int bs = config.kv_group_block_sizes[g];
      config.paged_kv_indptr_buffer[g][num_reqs] = num_pages_g[g];
      int num_new_pages_g = (initial_step + num_new_tokens + bs - 1) / bs;
      config.paged_kv_last_page_len_buffer[g][num_reqs] =
          (initial_step + num_new_tokens) % bs;
      for (int j = 0; j < num_new_pages_g; j++) {
        MPK_REQUIRE_FREE_PAGE(page_queue_head, page_queue_tail);
        config.paged_kv_indices_buffer[g][num_pages_g[g] + j] =
            config.page_queue[page_queue_head % MPK_MAX_NUM_PAGES];
        page_queue_head++;
      }
      num_pages_g[g] += num_new_pages_g;
    }

    num_tokens += num_new_tokens;
    num_reqs++;
  }

  // ── Step 5: clear unused slots ─────────────────────────────────────────────
  for (int i = num_reqs; i < MPK_MAX_NUM_BATCHED_REQUESTS; i++) {
    config.request_ids[i] = -1;
    config.request_rids[i] = -1;
  }
  for (int i = num_reqs; i <= MPK_MAX_NUM_BATCHED_REQUESTS; i++) {
    config.qo_indptr_buffer[i] = num_tokens;
    for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
      config.paged_kv_indptr_buffer[g][i] = num_pages_g[g];
    }
  }

  // ── Step 6: update cursors and spin-wait / shutdown ────────────────────────
  *config.page_queue_head = page_queue_head;
  *config.page_queue_tail = page_queue_tail;
  *config.gpu_req_head = gpu_req_head;
  *config.gpu_comp_tail = gpu_comp_tail;
  *config.free_row_top = free_row_top;

  // If the batch is completely empty (no active requests, ring empty),
  // spin-wait instead of exiting so the kernel stays alive for future
  // requests.  Check shutdown signal to terminate.
  if (num_tokens == 0) {
    if (ld_acquire_sys_i32(config.pinned_shutdown) != 0) {
      return false; // terminate kernel
    }
    __nanosleep(100);
    return true; // idle — keep kernel alive, scheduler will re-invoke
  }

  return (num_tokens > 0);
}
#endif

#ifdef MODE_ONLINE_NOTOKEN
__device__ __forceinline__ bool prepare_next_batch(RuntimeConfig const &config,
                                                   size_t iteration_num = 0) {
  // TODO: iteration_num is a current workaround
  // We may consider split EVENT_END_OF_TASK_GRAPH into
  // EVENT_END_OF_TASK_GRAPH and EVENT_START_OF_TASK_GRAPH
  if (iteration_num > 0) {
    return false;
  } else { // iteration_num == 0
    return true;
  }
}
#endif

__device__ __forceinline__ int get_rand_sched_id(size_t event_index,
                                                 int worker_id,
                                                 int num_workers,
                                                 int num_schedulers) {
  // const size_t seed = 0xac4c1b51;
  // size_t x = event_index * seed;
  // x ^= x >> 17;
  // x *= worker_id;
  //  x *= 0xed5ad4bb;
  // x ^= x >> 11;
  size_t x = worker_id;
  return x / ((num_workers + num_schedulers - 1) / num_schedulers);
}

__device__ __forceinline__ void
    get_first_last_ids(unsigned long long int num_elements,
                       unsigned long long int num_workers,
                       unsigned long long int my_id,
                       unsigned long long int *my_first_element,
                       unsigned long long int *my_last_element) {
  unsigned long long int num_elements_per_worker = num_elements / num_workers;
  unsigned long long int reminder = num_elements % num_workers;
  if (my_id < reminder) {
    *my_first_element = (num_elements_per_worker + 1) * my_id;
    *my_last_element = *my_first_element + num_elements_per_worker + 1;
  } else {
    *my_first_element = num_elements_per_worker * my_id + reminder;
    *my_last_element = *my_first_element + num_elements_per_worker;
  }
}

__device__ __forceinline__ void terminate_schedulers(RuntimeConfig config) {
  // Event ID 0 is the termination event
  int num_schedulers =
      config.num_local_schedulers + config.num_remote_schedulers;
  for (int i = 0; i < num_schedulers; i++) {
    // size_t last_event_id =
    //     atomicAdd(&config.sched_queue_next_free_event_id[i], 1);
    size_t last_event_id =
        atom_add_release_gpu_u64(&config.sched_queue_next_free_event_id[i], 1);
    st_relaxed_gpu_u64(
        &config.sched_queues[i][mpk_ring::index<(MPK_RING_INDEX_MASK&2)!=0>(last_event_id,config.per_sched_queue_len)], 0);
    // Use st.relaxed to make sure sched_queue updates are visible to scheduler
    // CTAs before incrementing its last_ready_event_id
    size_t old;
    do {
      // old = atomicCAS(&config.sched_queue_last_ready_event_id[i],
      //                 last_event_id,
      //                 last_event_id + 1);
      old = atom_cas_release_gpu_u64(&config.sched_queue_last_ready_event_id[i],
                                     last_event_id,
                                     last_event_id + 1);
    } while (old != last_event_id);
  }
}

__device__ __forceinline__ void worker_checker(RuntimeConfig config) {
  assert(gridDim.y == 1);
  assert(gridDim.z == 1);
  // Each worker SM serves a single worker
  // Each scheduelr SM serves four schedulers
  // int num_schedulers =
  //    config.num_local_schedulers + config.num_remote_schedulers;

  assert(gridDim.x == config.num_workers);
  assert(config.num_workers <= MAX_NUM_WORKERS);
  // We will reinterpret TaskDesc as an array of integers to
  // collectively load it from device to shared memory
  static_assert(sizeof(TaskDesc) % sizeof(int) == 0);
}

__device__ __forceinline__ void scheduler_checker(RuntimeConfig config) {
  assert(gridDim.y == 1);
  assert(gridDim.z == 1);
  // Each worker SM serves a single worker
  // Each scheduelr SM serves four schedulers
  // int num_schedulers =
  //    config.num_local_schedulers + config.num_remote_schedulers;

  assert(config.num_workers <= MAX_NUM_WORKERS);
}

__device__ __forceinline__ void persistent_checker(RuntimeConfig config) {
  assert(gridDim.y == 1);
  assert(gridDim.z == 1);
  // Each worker SM serves a single worker
  // Each scheduler SM serves four schedulers
  int const num_schedulers =
      config.num_local_schedulers + config.num_remote_schedulers;
  int const num_schedulers_per_sm = SCHEDULERS_PER_BLOCK;
  assert(num_schedulers % num_schedulers_per_sm == 0);
  assert(gridDim.x ==
         config.num_workers + num_schedulers / num_schedulers_per_sm
#ifdef MPK_DYNAMIC_ROLES
         - MPK_LENDING_BLOCKS
#endif
         );
  assert(config.num_workers <= MAX_NUM_WORKERS);
  // We will reinterpret TaskDesc as an array of integers to
  // collectively load it from device to shared memory
  static_assert(sizeof(TaskDesc) % sizeof(int) == 0);
  // assert(blockDim.x >= 128);
}

#ifndef MPK_QUEUE_PREFETCH_CAP
#define MPK_QUEUE_PREFETCH_CAP 16
#endif
static_assert(MPK_QUEUE_PREFETCH_CAP>=1 && MPK_QUEUE_PREFETCH_CAP<=20);
#if defined(MPK_ZERO_STATIC_ENTRY) && (!defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0)
#error "Static worker entry requires the zero-lending identity control"
#endif
#ifdef MPK_EXPLICIT_WORKER_STATE
constexpr int MPK_STATE_SLOTS = std::min(
    (mirage::runtime::WORKER_RESERVED_STATIC_SHARED_MEMORY_SIZE - 56) /
        static_cast<int>(sizeof(TaskDesc) + sizeof(TaskId)), MPK_QUEUE_PREFETCH_CAP);
struct alignas(16) DynamicWorkerShared {
  alignas(16) unsigned char descriptors[MPK_STATE_SLOTS * sizeof(TaskDesc)];
  TaskId task_ids[MPK_STATE_SLOTS];
  TaskId *queues[2];
  int queue_ids[2];
  size_t next_pos[2], last_pos[2];
};
static_assert(sizeof(DynamicWorkerShared) <= mirage::runtime::WORKER_RESERVED_STATIC_SHARED_MEMORY_SIZE);
#endif
#if defined(MPK_DYNAMIC_ROLES) && !defined(MPK_EXPLICIT_WORKER_STATE)
__device__ __noinline__
#else
__device__ __forceinline__
#endif
void execute_worker(RuntimeConfig config
#ifdef MPK_EXPLICIT_WORKER_STATE
    , DynamicWorkerShared &worker_state
#endif
#ifdef MPK_DYNAMIC_ROLES
    , int borrowed_worker = -1, unsigned long long stop_at = ~0ull
#endif
    ) {
  // Make sure overall smem usage here do not exceed 3KB
  // last_task_pos: 2 * 8 = 16 B
  // next_task_pos: 2 * 8 = 16 B
  // worker_queue_ids: 2 * 4 = 8 B
  // worker_queues: 2 * 8 = 16 B
  // remaining: 3016 B

  constexpr int POLICY_SHARED_BYTES = MPK_QUEUE_POLICY == 0 ? 0 : 16;
  constexpr int TASK_DESCS_BUFFER_LENGTH = std::min(
      (mirage::runtime::WORKER_RESERVED_STATIC_SHARED_MEMORY_SIZE - 56 -
       POLICY_SHARED_BYTES) /
          (int)(sizeof(TaskDesc) + sizeof(TaskId)),
      MPK_QUEUE_PREFETCH_CAP);
#ifdef MPK_EXPLICIT_WORKER_STATE
  static_assert(TASK_DESCS_BUFFER_LENGTH == MPK_STATE_SLOTS);
  TaskDesc *task_descs = reinterpret_cast<TaskDesc *>(worker_state.descriptors);
  auto &task_ids = worker_state.task_ids;
#else
  __shared__ TaskDesc task_descs[TASK_DESCS_BUFFER_LENGTH];
  __shared__ TaskId task_ids[TASK_DESCS_BUFFER_LENGTH];
#endif
#if MPK_QUEUE_POLICY != 0
  static_assert(TASK_DESCS_BUFFER_LENGTH > 0 && TASK_DESCS_BUFFER_LENGTH <= 16);
  __shared__ uint32_t pending_mask, ready_mask;
  __shared__ int selected_slot;
#endif
#ifdef MPK_EXPLICIT_WORKER_STATE
  auto &worker_queues = worker_state.queues;
  auto &worker_queue_ids = worker_state.queue_ids;
  auto &next_task_pos = worker_state.next_pos;
  auto &last_task_pos = worker_state.last_pos;
#else
  __shared__ TaskId *worker_queues[2];
  __shared__ int worker_queue_ids[2];
  __shared__ size_t next_task_pos[2];
  __shared__ size_t last_task_pos[2];
#endif

#ifdef MPK_ENABLE_PROFILING
  PROFILER_CLOSURE_PARAMS_DECL;
  PROFILER_INIT_LAYOUT(
      static_cast<uint64_t *>(config.profiler_buffer),
      blockIdx.x,
      config.num_workers + (config.num_local_schedulers +
                            config.num_remote_schedulers) / SCHEDULERS_PER_BLOCK,
      (threadIdx.x % WORKER_NUM_THREADS == 0));

#endif
  int const worker_id =
#ifdef MPK_DYNAMIC_ROLES
      borrowed_worker >= 0 ? borrowed_worker :
#endif
      blockIdx.x;
  worker_queues[0] = config.worker_queues[worker_id];
  worker_queue_ids[0] = worker_id;
  int num_worker_queues = 1;
#ifndef MPK_SINGLE_LOCAL_QUEUE
  if (config.num_gpus > 1) {
    worker_queues[num_worker_queues] =
        config.worker_queues[worker_id + config.num_workers];
    worker_queue_ids[num_worker_queues] = worker_id + config.num_workers;
    num_worker_queues++;
  }
#endif

  if (threadIdx.x == 0) {
    for (int i = 0; i < 2; i++) {
      next_task_pos[i] =
#ifdef MPK_DYNAMIC_ROLES
          borrowed_worker >= 0 && i == 0
              ? config.dynamic_worker_read_pos[worker_id] :
#endif
          0;
    }
    for (int i = 0; i < 2; i++) {
      // A borrowed worker re-enters at a saved cursor. Starting the cached
      // tail below that cursor bypasses the empty-queue reload and can reuse
      // descriptors from the preceding pass.
      last_task_pos[i] = next_task_pos[i];
    }
    // num_loaded_tasks = 0;
  }

#ifdef MPK_DYNAMIC_ROLES
  __syncthreads(); // queue cursors initialized before a finite-pass exit test
#endif
#if MPK_QUEUE_POLICY != 0
  if (threadIdx.x == 0) { pending_mask = 0; ready_mask = 0; }
  __syncthreads();
#endif
  int queue_pos = 0, queue_len = 0;
#ifdef MPK_ENABLE_PROFILING
  size_t task_counter = 0;
#endif
  while (true) {
    // fetch next task from a task queue if task_descs is empty
#if MPK_QUEUE_POLICY != 0
    if (pending_mask == 0) {
#else
    if (queue_pos == queue_len) {
#endif
#ifdef MPK_DYNAMIC_ROLES
      if (borrowed_worker >= 0 && next_task_pos[0] >= stop_at) {
        if (threadIdx.x == 0) {
          unsigned long long old = config.dynamic_worker_read_pos[worker_id];
          config.dynamic_worker_read_pos[worker_id] = next_task_pos[0];
          config.dynamic_role_stats[2*worker_id] += 1;
          config.dynamic_role_stats[2*worker_id+1] += next_task_pos[0] - old;
        }
        __syncthreads();
        return;
      }
#endif
      SM_W_START(1); // queue wait and descriptor loading
#if MPK_STATIC_STREAM_MODE==2
      // Shared cursor aliases are private to this worker in direct-stream mode:
      // next_pos[0]=next ordinary row, last_pos[0]=current epoch,
      // next_pos[1]=loaded count, last_pos[1]=active,
      // queue_ids[0]=whether the one loaded descriptor is BEGIN.
      // The extra global scheduler producer cursor is otherwise unused here.
      const int control_slot=config.num_local_schedulers+config.num_remote_schedulers;
      const size_t total_tasks=config.all_events[1].last_task_id;
      const size_t rows=mpk_stream::row_count(total_tasks,config.num_workers,worker_id);
      if(threadIdx.x==0) {
        worker_queue_ids[0]=0;
        last_task_pos[1]=1;
        if(last_task_pos[0]==0 || next_task_pos[0]==rows) {
          const unsigned long long next_epoch=last_task_pos[0]+1;
          if(static_cast<size_t>(worker_id)==mpk_stream::control_worker(next_epoch,total_tasks,config.num_workers,config.num_local_schedulers)) {
            // END alone does NOT drain other workers. Every worker retains its
            // own previous-epoch order before reaching this admission point.
            if(last_task_pos[0]) {
              const size_t end=config.num_events-1;
              const EventCounter needed=static_cast<EventCounter>(config.all_event_num_triggers[end])*last_task_pos[0];
              while(ld_acquire_local_dependency_u64(&config.all_event_counters[end])<needed) __nanosleep(10);
            }
            bool more=prepare_next_batch(config);
            if(more) {
              last_task_pos[0]=next_epoch;next_task_pos[0]=0;
              worker_queue_ids[0]=1;
            } else {
              // Publish a failed-next-epoch marker, never a global early exit.
              st_release_gpu_u64(&config.sched_queue_next_free_event_id[control_slot],next_epoch);
              last_task_pos[1]=0;
            }
          } else {
            const EventCounter needed=static_cast<EventCounter>(config.all_event_num_triggers[1])*next_epoch;
            while(true) {
              if(ld_acquire_local_dependency_u64(&config.all_event_counters[1])>=needed) break;
              if(ld_acquire_gpu_u64(&config.sched_queue_next_free_event_id[control_slot])>=next_epoch) {
                // STOP may have overtaken a stale first ROOT read. Reacquire
                // ROOT after acquiring STOP so lagging workers drain all epochs.
                if(ld_acquire_local_dependency_u64(&config.all_event_counters[1])<needed) last_task_pos[1]=0;
                break;
              }
              __nanosleep(10);
            }
            if(last_task_pos[1]) {last_task_pos[0]=next_epoch;next_task_pos[0]=0;}
          }
        }
        if(last_task_pos[1]) {
          next_task_pos[1]=worker_queue_ids[0] ? 1 : mpk_stream::batch_size(rows,next_task_pos[0],TASK_DESCS_BUFFER_LENGTH);
          if(!worker_queue_ids[0]) next_task_pos[0]+=next_task_pos[1];
        }
      }
      __syncthreads();
      if(!last_task_pos[1]) {SM_W_END(1);return;}
      const int num_loaded_tasks=static_cast<int>(next_task_pos[1]);
      assert(num_loaded_tasks>0);
      if(threadIdx.x<num_loaded_tasks) {
        const size_t position=worker_queue_ids[0] ? 1 : mpk_stream::task_position(config.num_workers,worker_id,next_task_pos[0]-num_loaded_tasks+threadIdx.x);
        task_ids[threadIdx.x]=compute_task_id(last_task_pos[0],position);
      }
      __syncthreads();
#else
      int queue_idx = 0;
      if (threadIdx.x == 0) {
        while (next_task_pos[queue_idx] == last_task_pos[queue_idx]) {
          last_task_pos[queue_idx] =
              ld_acquire_gpu_u64(&config.worker_queue_last_ready_task_id
                                      [worker_queue_ids[queue_idx]]);
#ifdef MPK_DYNAMIC_ROLES
          if (borrowed_worker >= 0 && queue_idx == 0 &&
              last_task_pos[0] > stop_at) last_task_pos[0] = stop_at;
#endif
          if (next_task_pos[queue_idx] < last_task_pos[queue_idx]) {
            break;
          } else {
            queue_idx =
                (queue_idx == num_worker_queues - 1) ? 0 : queue_idx + 1;
          }
          // nanosleep to avoid overwhelming I/O
          __nanosleep(10);
        }
        assert(next_task_pos[queue_idx] + config.per_worker_queue_len >
               last_task_pos[queue_idx]);
      }
      __syncthreads();
      int num_loaded_tasks =
          min((int)(last_task_pos[queue_idx] - next_task_pos[queue_idx]),
              TASK_DESCS_BUFFER_LENGTH);
      // Load task ids
      if (threadIdx.x < num_loaded_tasks) {
        task_ids[threadIdx.x] = ld_relaxed_gpu_u64(
            &worker_queues[queue_idx][mpk_ring::index<(MPK_RING_INDEX_MASK&1)!=0>(next_task_pos[queue_idx]+threadIdx.x, config.per_worker_queue_len)]);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
#ifdef MPK_ENABLE_VERBOSE
        for (int i = 0; i < num_loaded_tasks; i++) {
          printf(
              "[%d][FTCH] worker_id(%d) queue_idx(%d) next_task_pos(%llu, "
              "%llu) last_task_pos(%llu, %llu) "
              "task_id(%llu) task_type(%d) event_id(%llx) \n",
              config.my_gpu_id,
              worker_id,
              queue_idx,
              next_task_pos[0],
              next_task_pos[1],
              last_task_pos[0],
              last_task_pos[1],
              get_task_position_index(task_ids[i]),
              config.all_tasks[get_task_position_index(task_ids[i])].task_type,
              config.all_tasks[get_task_position_index(task_ids[i])]
                  .trigger_event);
        }
#endif
        next_task_pos[queue_idx] += num_loaded_tasks;
      }
#endif // direct stream versus ordinary scheduler queue
      // Load task descs
      static_assert(sizeof(TaskDesc) % 16 == 0);
      constexpr int TASK_SIZE = sizeof(TaskDesc) / 16; // 128b copy-async
      for (int i = threadIdx.x; i < num_loaded_tasks * TASK_SIZE;
           i += blockDim.x) {
        int task_idx = i / TASK_SIZE;
        int offset = i % TASK_SIZE;
        ::kernel::load_smem(reinterpret_cast<char *>(task_descs) + i * 16,
                            reinterpret_cast<char *>(
                                config.all_tasks +
                                get_task_position_index(task_ids[task_idx])) +
                                offset * 16);
      }
      ::kernel::cp_async_fence();
      ::kernel::cp_async_wait<0>();
      __syncthreads();
      queue_pos = 0;
      queue_len = num_loaded_tasks;
#if MPK_QUEUE_POLICY != 0
      if (threadIdx.x == 0) {
        pending_mask = (uint32_t(1) << queue_len) - 1;
        ready_mask = 0;
      }
      __syncthreads();
#endif
      SM_W_END(1);
    }
#if MPK_QUEUE_POLICY != 0
    // Bitmap is private to this worker and buffer epoch. It caches readiness;
    // blocked slots still need counter checks. No cross-worker ownership change.
    SM_W_START(7);
    if (threadIdx.x == 0) {
      uint32_t eligible = mirage::queue_policy::eligible_mask(
          pending_mask, task_ids, task_descs, queue_len);
      int priorities[TASK_DESCS_BUFFER_LENGTH] = {};
      for (int i = 0; i < queue_len; ++i) {
#if MPK_QUEUE_POLICY == 2
        if (eligible & (uint32_t(1) << i))
          priorities[i] = config.task_priorities[
              get_task_position_index(task_ids[i])];
#endif
      }
      // Refresh ALL unknown eligible slots before choosing: a newly ready
      // higher-priority task must not be hidden by an already-ready bit.
      do {
        uint32_t unknown = eligible & ~ready_mask;
#if MPK_QUEUE_POLICY == 3
        int cached = mirage::queue_policy::first_slot(eligible & ready_mask);
        if (cached >= 0) unknown &= (uint32_t(1) << cached) - 1;
#endif
        while (unknown) {
          int i = mirage::queue_policy::first_slot(unknown);
          uint32_t bit = uint32_t(1) << i;
          unknown &= ~bit;
          EventId event = task_descs[i].dependent_event;
          bool ready = event == EVENT_INVALID_ID;
          if (!ready) {
            assert(get_event_gpu_id(event) == config.my_gpu_id);
            size_t e = get_event_position_index(event);
            EventCounter needed = static_cast<EventCounter>(
                config.all_event_num_triggers[e]) *
                get_task_iteration_num(task_ids[i]);
            if (is_nvshmem_event(event)) {
#if defined(USE_NVSHMEM)
              // Fetch only decides eligibility. The existing wait below is
              // retained to establish NVSHMEM data visibility before compute.
              ready = nvshmem_signal_fetch(reinterpret_cast<uint64_t *>(
                  &config.all_event_counters[e])) == needed;
#else
              assert(false && "remote dependency requires NVSHMEM");
#endif
            } else {
#if MPK_QUEUE_POLICY == 3
              unsigned epoch = get_task_iteration_num(task_ids[i]);
              if (epoch >= config.ready_epochs) __trap();
              size_t word = mirage::queue_policy::ready_word_index(
                  e, epoch, config.ready_words_per_epoch);
              ready = (ld_acquire_gpu_u64(&config.ready_event_bits[word]) &
                       mirage::queue_policy::ready_bit(e)) != 0;
#else
              ready = ld_acquire_sys_u64(&config.all_event_counters[e]) >= needed;
#endif
            }
          }
          if (ready) {
            ready_mask |= bit;
#if MPK_QUEUE_POLICY == 3
            break; // earliest newly ready slot; no priority scan
#endif
          }
        }
        selected_slot = mirage::queue_policy::choose_slot(
            ready_mask & eligible, priorities);
        if (selected_slot < 0) __nanosleep(10);
      } while (selected_slot < 0);
    }
    __syncthreads();
    queue_pos = selected_slot;
    SM_W_END(7);
#endif
    TaskDesc *task_desc = task_descs + queue_pos;
#ifdef MPK_ENABLE_PROFILING
    if (task_desc->task_type != TASK_TERMINATE) {
      PROFILER_TASK_METADATA(490, get_task_position_index(task_ids[queue_pos]));
      PROFILER_TASK_METADATA(491, get_task_iteration_num(task_ids[queue_pos]));
      PROFILER_TASK_METADATA(492, get_event_position_index(task_desc->dependent_event));
      // Includes polling and the following block barrier, even if already ready.
      PROFILER_EVENT_START(205, task_counter);
    }
#endif
    SM_W_START(2);
    // Make sure task is ready before start execution
    if (threadIdx.x == 0) {
#ifdef MPK_LOCAL_REDUCE_READY
      // The remote signal covers peer contributions, not this GPU's input.
      // Task IDs identify the iteration; FIFO placement need not order the
      // local producer before this reduction on a different worker.
      if (task_desc->task_type == TASK_REDUCE) {
#if MPK_QUEUE_POLICY == 0
        SM_W_START(7);
#endif
        EventId local_event = config.local_reduce_dependencies[
            get_task_position_index(task_ids[queue_pos])];
        assert(local_event != EVENT_INVALID_ID);
        size_t local_index = get_event_position_index(local_event);
        EventCounter needed = static_cast<EventCounter>(
            config.all_event_num_triggers[local_index]) *
            get_task_iteration_num(task_ids[queue_pos]);
        while (ld_acquire_sys_u64(&config.all_event_counters[local_index]) < needed)
          __nanosleep(10);
#if MPK_QUEUE_POLICY == 0
        SM_W_END(7);
#endif
      }
#endif
      if (task_desc->dependent_event != EVENT_INVALID_ID) {
        // Wait until the event has been triggered enough times
        EventId event_id = task_desc->dependent_event;
        assert(get_event_gpu_id(event_id) == config.my_gpu_id);
        size_t event_index = get_event_position_index(event_id);
        EventCounter needed_counts =
            static_cast<EventCounter>(
                config.all_event_num_triggers[event_index]) *
            get_task_iteration_num(task_ids[queue_pos]);
        EventCounter actual_counts = 0;
        if (is_nvshmem_event(event_id)) {
#if defined(USE_NVSHMEM)
          nvshmem_signal_wait_until(
              reinterpret_cast<uint64_t *>(
                  &config.all_event_counters[event_index]),
              NVSHMEM_CMP_EQ,
              needed_counts);
#endif
        } else {
          while (actual_counts < needed_counts) {
            actual_counts =
                ld_acquire_local_dependency_u64(&config.all_event_counters[event_index]);
#ifdef MPK_SKIP_READY_SLEEP
            if (actual_counts < needed_counts)
#endif
              __nanosleep(10);
          }
        }
      }
    }
    // Thread 0 has finished checking/polling its dependency counter.
    SM_W_END(2);
    SM_W_START(30); // thread-0 interval around the existing block barrier
    __syncthreads();
    SM_W_END(30);

#ifdef MPK_ENABLE_PROFILING
    if (task_desc->task_type != TASK_TERMINATE) {
      PROFILER_EVENT_END(205, task_counter);
      PROFILER_EVENT_START(task_desc->task_type, task_counter);
    }
#endif

    if (task_desc->task_type >= 101 && task_desc->task_type <= 121) {
      SM_W_START(8 + task_desc->task_type - 101);
    } else if (task_desc->task_type == TASK_NVSHMEM_ALLGATHER_STRIDED_PUT ||
               task_desc->task_type == TASK_NVSHMEM_TILE_ALLREDUCE) {
      SM_W_START(31);
    }
    if (task_desc->task_type == TASK_BEGIN_TASK_GRAPH) { SM_W_INSTANT(29); }
    // Successfully fetched a new task
    if (task_desc->task_type == TASK_TERMINATE) {
      // Terminate
      return;
    } else if (task_desc->task_type == TASK_BEGIN_TASK_GRAPH) {
      // Do nothing
    } else {
      // Dispatch trace: D=dispatch start, F=finish
      bool _trace_t =
          task_desc->task_type == 275 || task_desc->task_type == 276 ||
          task_desc->task_type == 277 || task_desc->task_type == 287 ||
          task_desc->task_type == 288 || task_desc->task_type == 248 ||
          task_desc->task_type == 249 || task_desc->task_type == 302 ||
          task_desc->task_type == 278 || task_desc->task_type == 154 ||
          task_desc->task_type == 280 || task_desc->task_type == 118 ||
          task_desc->task_type == 281 || task_desc->task_type == 253 ||
          task_desc->task_type == 258 || task_desc->task_type == 259 ||
          task_desc->task_type == 261 || task_desc->task_type == 262 ||
          task_desc->task_type == 101;
#ifdef MPK_ENABLE_VERBOSE
      if (threadIdx.x == 0) {
        printf("[worker] _execute_task EXECUTE_TASK %d\n",
               task_desc->task_type);
      }
#endif
      _execute_task(task_desc, config);
    }
    __syncthreads();

#ifdef MPK_ENABLE_PROFILING
    if (task_desc->task_type != TASK_TERMINATE) {
      PROFILER_EVENT_END(task_desc->task_type, task_counter++);
    }
#endif

    if (task_desc->task_type >= 101 && task_desc->task_type <= 121) {
      SM_W_END(8 + task_desc->task_type - 101);
    } else if (task_desc->task_type == TASK_NVSHMEM_ALLGATHER_STRIDED_PUT ||
               task_desc->task_type == TASK_NVSHMEM_TILE_ALLREDUCE) {
      SM_W_END(31);
    }
    SM_W_START(3);
    // Trigger event
    if (threadIdx.x == 0) {
      EventId event_id = task_desc->trigger_event;
      size_t event_index = get_event_position_index(event_id);
      if (!is_nvshmem_event(event_id)) {
        size_t gpu_id = get_event_gpu_id(event_id);
        assert(gpu_id == config.my_gpu_id);
        // Case 1: Trigger a local non-nvshmem event
        // int count = atomicSub(&config.all_event_counters[event_index], 1);
#ifdef MPK_FAST_EMPTY_SIGNALS
        if (event_index != 1 && event_index != static_cast<size_t>(config.num_events-1)) {
          // Prelaunched tasks only need counter visibility; no enqueue follows.
          atom_add_release_gpu_u64(&config.all_event_counters[event_index], 1);
        } else {
#endif
#if MPK_TRIGGER_METADATA_MODE!=0
        // Immutable from host initialization through this kernel invocation.
#if MPK_TRIGGER_METADATA_MODE==4
        const int num_triggers=__ldg(&config.all_event_num_triggers[event_index]);
#else
        const int num_triggers=config.all_event_num_triggers[event_index];
#endif
#endif
#if MPK_TRIGGER_METADATA_MODE==2 || MPK_TRIGGER_METADATA_MODE==3
        if(event_index>1 && event_index<static_cast<size_t>(config.num_events-1) && num_triggers==1) {
#if MPK_TRIGGER_METADATA_MODE==2
          // Same predicate/bookkeeping as mode3, retaining atomic addition.
          atom_add_release_gpu_u64(&config.all_event_counters[event_index],1);
#else
          st_release_gpu_u64(&config.all_event_counters[event_index],
                            get_task_iteration_num(task_ids[queue_pos]));
#endif
        } else {
#elif defined(MPK_SINGLE_PRODUCER_STORE)
        // Mode zero reproduces the previously tested store implementation.
        if(event_index!=1 && event_index!=static_cast<size_t>(config.num_events-1) &&
           config.all_event_num_triggers[event_index]==1) {
          st_release_gpu_u64(&config.all_event_counters[event_index],
                            get_task_iteration_num(task_ids[queue_pos]));
        } else {
#endif
        EventCounter count = atom_add_release_gpu_u64(
            &config.all_event_counters[event_index], 1);
#if MPK_TRIGGER_METADATA_MODE==0
        int num_triggers = config.all_event_num_triggers[event_index];
#endif
#ifdef MPK_ENABLE_VERBOSE
        printf("[%d][DONE] worker_id(%d) iter_num(%llu) task_idx(%llu) "
               "event_id(%llu) "
               "event_type(local) count(%llu)\n",
               config.my_gpu_id,
               worker_id,
               get_task_iteration_num(task_ids[queue_pos]),
               get_task_position_index(task_ids[queue_pos]),
               event_id,
               count);
#endif
        // if (threadIdx.x == 0 && task_desc->task_type == 251) {
        //     printf("[splitk_ev] event_index=%lu count=%llu num_triggers=%d
        //     iter=%llu\n",
        //           event_index, count, num_triggers,
        //           get_task_iteration_num(task_ids[queue_pos]));
        // }

        if ((count + 1) == static_cast<EventCounter>(num_triggers) *
                               get_task_iteration_num(task_ids[queue_pos])) {
#if MPK_QUEUE_POLICY == 3
          // Only the final local producer publishes readiness. The original
          // acquire-counter wait remains before execution for data visibility.
          unsigned epoch = get_task_iteration_num(task_ids[queue_pos]);
          if (epoch >= config.ready_epochs) __trap();
          size_t word = mirage::queue_policy::ready_word_index(
              event_index, epoch, config.ready_words_per_epoch);
          atomicOr(&config.ready_event_bits[word],
                   static_cast<unsigned long long>(
                       mirage::queue_policy::ready_bit(event_index)));
#endif
#ifdef MPK_ENABLE_PROFILING
          // Observed after the final completion-counter update, before enqueue.
          PROFILER_EVENT_INSTANT(206, task_counter);
          PROFILER_EVENT_START(TASK_SCHD_EVENTS, task_counter);
#endif
          EventDesc event_desc = config.all_events[event_index];
          // The event has been triggered enough times
          // Refresh the event counter
          // atom_add_release_gpu_u64(&config.all_event_counters[event_index],
          //                       event_desc.num_triggers);
          // Add the event to the schedule_queue
          // Note that events launching massive tasks are scheduled
          // to the global sched_queue
          if (event_desc.event_type == EVENT_EMPTY) {
            // Do nothing for empty event
          } else {
#if MPK_STATIC_STREAM_MODE!=2
            bool use_bcast_queue = false;
            if (event_desc.event_type == EVENT_LAUNCH_MASSIVE_TASKS ||
                event_desc.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {
              use_bcast_queue = true;
            }
            int sched_id =
                use_bcast_queue
                    ? config.num_local_schedulers + config.num_remote_schedulers
                    : get_rand_sched_id(event_index,
                                        worker_id,
                                        config.num_workers,
                                        config.num_local_schedulers);
#if (defined(MPK_DYNAMIC_ROLES) || defined(MPK_HIERARCHICAL) || defined(MPK_COORDINATOR_FIFO)) && !defined(MPK_ALLOW_ZERO_LENDING)
            if (!use_bcast_queue) sched_id = 0;
#endif
            size_t last_event_pos = atom_add_release_gpu_u64(
                &config.sched_queue_next_free_event_id[sched_id], 1);
            st_relaxed_gpu_u64(
                &config.sched_queues[sched_id][mpk_ring::index<(MPK_RING_INDEX_MASK&2)!=0>(last_event_pos,config.per_sched_queue_len)],
                event_index);
            // Use st.relaxed to make sure that the updated event_index is
            // visible to the scheduler CTA before updating its
            // last_ready_event_id
            size_t old;
            do {
              old = atom_cas_release_gpu_u64(
                  &config.sched_queue_last_ready_event_id[sched_id],
                  last_event_pos,
                  last_event_pos + 1);
            } while (old != last_event_pos);
#endif // direct streams retain counters but do not publish scheduler events
          }
#ifdef MPK_ENABLE_PROFILING
          PROFILER_EVENT_END(TASK_SCHD_EVENTS, task_counter++);
#endif
        }
#if defined(MPK_SINGLE_PRODUCER_STORE) || MPK_TRIGGER_METADATA_MODE==2
        }
#endif
#ifdef MPK_FAST_EMPTY_SIGNALS
        }
#endif
      } else {
        // Case 2: trigger a nvshmem event
        // TODO(Zepeng): This branch is no longer used. Sanitize later.
        assert(task_desc->task_type == TASK_NVSHMEM_ALLGATHER_STRIDED_PUT);
        // Note that nvshmem copy task signal counter during data copy
        // we don't need to do anything here is the task type is NVSHMEM_COPY
#ifdef MPK_ENABLE_VERBOSE
        printf("[%d][DONE] worker_id(%d) task_id(%llu) event_id(%llx) "
               "event_type(remote)\n",
               config.my_gpu_id,
               worker_id,
               get_task_position_index(task_ids[queue_pos]),
               event_id);
#endif
      }
    }
    SM_W_END(3);
#if MPK_QUEUE_POLICY != 0
    if (threadIdx.x == 0) {
      pending_mask &= ~(uint32_t(1) << queue_pos);
      ready_mask &= pending_mask;
    }
    __syncthreads();
#else
    queue_pos += 1;
#endif
  }
}

#ifdef MPK_HIERARCHICAL
__device__ __forceinline__ void hierarchical_admission(RuntimeConfig config,
                                                       unsigned long long epoch) {
  SM_S_START(8);
  // Outer coordinator lives on GPU 0; inner schedulers retain FIFO queues.
  nvshmem_ulonglong_p(&config.hierarchy_arrivals[config.my_gpu_id], epoch, 0);
  nvshmem_quiet();
  if (config.my_gpu_id == 0) {
    for (int rank = 0; rank < config.num_gpus; ++rank)
      nvshmem_ulonglong_wait_until(&config.hierarchy_arrivals[rank], NVSHMEM_CMP_GE, epoch);
    for (int rank = 0; rank < config.num_gpus; ++rank)
      nvshmem_ulonglong_p(config.hierarchy_release, epoch, rank);
    nvshmem_quiet();
  }
  nvshmem_ulonglong_wait_until(config.hierarchy_release, NVSHMEM_CMP_GE, epoch);
  config.hierarchy_stats[0] += 1;
  config.hierarchy_stats[1] = epoch;
  SM_S_END(8);
}
#endif

// Worker queue partitions have one scheduler writer. A release store
// publishes initialized descriptors; graph-control tasks must publish at once.
__device__ __forceinline__ void publish_worker_tail(
    RuntimeConfig const &config, size_t worker, size_t end, bool force) {
#ifdef MPK_QUEUE_PUBLISH_BATCH
  if (force || end % MPK_QUEUE_PUBLISH_BATCH == 0)
    st_release_gpu_u64(&config.worker_queue_last_ready_task_id[worker], end);
#else
  atom_add_release_gpu_u64(&config.worker_queue_last_ready_task_id[worker], 1);
#endif
}

__device__ __forceinline__ void execute_scheduler(RuntimeConfig config,
                                                  int offset) {
  int const num_schedulers =
      config.num_local_schedulers + config.num_remote_schedulers;
  // Only the first SCHEDULERS_PER_BLOCK warps run schedulers.
  int const num_schedulers_per_sm = SCHEDULERS_PER_BLOCK;
  int const warp_id = threadIdx.x / 32;
  // CANNOT use syncthreads below

#ifdef MPK_ENABLE_PROFILING
  PROFILER_CLOSURE_PARAMS_DECL;
#endif

  if (threadIdx.x % 32 == 0 && warp_id < num_schedulers_per_sm) {
    int const sched_id = blockIdx.x * num_schedulers_per_sm + warp_id + offset;
    SM_S_START(4);
    // if (threadIdx.x == 0) {
    //   int sched_id = (blockIdx.x - config.num_workers);
    int num_sched_queues = 1;
    size_t iteration_num = 0;
    EventId *sched_queues[2];
    int sched_queue_ids[2];
    sched_queues[0] = config.sched_queues[sched_id];
    sched_queue_ids[0] = sched_id;
    unsigned long long int my_first_worker, my_last_worker;

#ifdef MPK_ENABLE_PROFILING
    // Up to 4 scheduler warps share one block but the profiler has one
    // slot per block (num_groups=1).  Only warp 0 writes so events from
    // different warps don't interleave.
    PROFILER_INIT_LAYOUT(
        static_cast<uint64_t *>(config.profiler_buffer),
        config.num_workers + sched_id / SCHEDULERS_PER_BLOCK,
        config.num_workers + num_schedulers / SCHEDULERS_PER_BLOCK,
        (warp_id == 0));
    uint32_t sched_profiling_cnt = 0;
#endif

    if (sched_id < config.num_local_schedulers) {
      // local schedulers also (collectively) process events from
      // the global queue
      sched_queues[num_sched_queues] = config.sched_queues[num_schedulers];
      sched_queue_ids[num_sched_queues] = num_schedulers;
      num_sched_queues++;
      get_first_last_ids(config.num_workers,
                         config.num_local_schedulers,
                         sched_id,
                         &my_first_worker,
                         &my_last_worker);
    } else {
      get_first_last_ids(config.num_workers,
                         config.num_remote_schedulers,
                         sched_id - config.num_local_schedulers,
                         &my_first_worker,
                         &my_last_worker);
      // Remote schedulers send tasks to remove worker queue
      // whose ids start from config.num_workers
      my_first_worker += config.num_workers;
      my_last_worker += config.num_workers;
    }

    // ONLY can run when comment this chunk
#ifdef MPK_ENABLE_VERBOSE
    printf("[SCHD] sched_id(%d) first_worker(%llu) last_worker(%llu)\n",
           sched_id,
           my_first_worker,
           my_last_worker);
#endif
    size_t cur_event_pos[2], last_event_pos[2];
    for (int i = 0; i < 2; i++) {
      cur_event_pos[i] = 0;
      last_event_pos[i] = 0;
    }

    size_t worker_queue_next_free_task_pos[MAX_WORKER_PER_SCHEDULER];
    for (int i = 0; i < MAX_WORKER_PER_SCHEDULER; i++) {
      worker_queue_next_free_task_pos[i] = 0;
    }

    // if (sched_id == 0) {
    //   worker_queue_next_free_task_pos[0] = 1;
    // }
    int next_worker = my_first_worker;
    int queue_idx = 0;
    while (true) {
      SM_S_START(5);
      while (cur_event_pos[queue_idx] == last_event_pos[queue_idx]) {
        //__threadfence();
        // last_event_id = config.sched_queue_last_ready_event_id[sched_id];
        // last_event_id =
        //    atomicAdd(&config.sched_queue_last_ready_event_id[sched_id], 0);
        last_event_pos[queue_idx] = ld_acquire_gpu_u64(
            &config
                 .sched_queue_last_ready_event_id[sched_queue_ids[queue_idx]]);

        if (cur_event_pos[queue_idx] < last_event_pos[queue_idx]) {
          break;
        } else {
          queue_idx = (queue_idx == num_sched_queues - 1) ? 0 : queue_idx + 1;
        }
        // nanosleep to avoid overwhelming I/O
        __nanosleep(10);
      }
      SM_S_END(5);
      SM_S_START(6);
      // Make sure the schedule queue is not overflow
      assert(cur_event_pos[queue_idx] + config.per_sched_queue_len >
             last_event_pos[queue_idx]);
      // Launch new tasks
      // Use ld.acquire to read latest events
      EventId event_id = ld_relaxed_gpu_u64(
          &sched_queues[queue_idx]
                       [mpk_ring::index<(MPK_RING_INDEX_MASK&2)!=0>(cur_event_pos[queue_idx],config.per_sched_queue_len)]);
      EventDesc e = config.all_events[event_id];
      if (is_termination_event(event_id, e)) {
        // terminate all workers
        if (sched_id < config.num_local_schedulers) {
          for (int i = my_first_worker; i < my_last_worker; i++) {
            size_t last_task_id =
                worker_queue_next_free_task_pos[i - my_first_worker]++;
            st_relaxed_gpu_u64(
                &config.worker_queues[i][mpk_ring::index<(MPK_RING_INDEX_MASK&1)!=0>(last_task_id,config.per_worker_queue_len)],
                0);
            publish_worker_tail(config, i, last_task_id + 1, true);
          }
        }
        SM_S_END(6);
        SM_S_END(4);
        return;
      }
      // This is the ending task of the current task graph
      if (e.event_type == EVENT_END_OF_TASK_GRAPH) {
#ifdef MPK_HIERARCHICAL
        assert(sched_id == 0);
        hierarchical_admission(config, iteration_num + 1);
#endif
        SM_S_START(7);
#ifdef MPK_ENABLE_VERBOSE
        printf("[SCHD] END_OF_TASK_GRAPH\n");
#endif
#ifdef MPK_ENABLE_PROFILING
        PROFILER_EVENT_START(TASK_SCHD_PREPARE_BATCH, sched_profiling_cnt);
#endif
#ifdef MODE_ONLINE_NOTOKEN
        if (!prepare_next_batch(config, iteration_num))
#else
        if (!prepare_next_batch(config))
#endif
        {
#ifdef MPK_ENABLE_PROFILING
          PROFILER_EVENT_END(TASK_SCHD_PREPARE_BATCH, sched_profiling_cnt++);
#endif
          terminate_schedulers(config);
        } else {
#ifdef MPK_ENABLE_PROFILING
          PROFILER_EVENT_END(TASK_SCHD_PREPARE_BATCH, sched_profiling_cnt++);
#endif
          // Launch task 1 (begin_task_graph) for the next iteration
          size_t last_task_id =
              worker_queue_next_free_task_pos[next_worker - my_first_worker]++;
          st_relaxed_gpu_u64(
              &config.worker_queues[next_worker]
                                   [mpk_ring::index<(MPK_RING_INDEX_MASK&1)!=0>(last_task_id,config.per_worker_queue_len)],
              compute_task_id(iteration_num + 1, 1 /*begin_task_graph*/));
          // Use st.relaxed to make sure writes to worker_queues is visible to
          // worker CTAs before we increase its last_ready_task_id
          publish_worker_tail(config, next_worker, last_task_id + 1, true);
#ifdef MPK_ENABLE_VERBOSE
          printf("[%d][SCHD]EVENT_END_OF_TASK_GRAPH schd_id(%d) "
                 "iter_num(%llu) task_idx(1) "
                 "worker_id(%d) "
                 "worker_last_ready_pos(%llu)\n",
                 config.my_gpu_id,
                 sched_id,
                 iteration_num + 1,
                 next_worker,
                 last_task_id + 1);
#endif
#ifndef MPK_STABLE_ROOT_ASSIGNMENT
          next_worker = (next_worker == my_last_worker - 1) ? my_first_worker
                                                            : next_worker + 1;
#endif
        }
        SM_S_END(7);
      } else if (e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {
        iteration_num = iteration_num + 1;
        // assign event in a round-robin fashion
        // Split event across local schedulers
        assert(sched_id < config.num_local_schedulers);
        for (size_t i = 0;
             i < (e.last_task_id - e.first_task_id + config.num_workers - 1) /
                     config.num_workers;
             i++) {
          for (size_t j = my_first_worker; j < my_last_worker; j++) {
            size_t position_index =
                e.first_task_id + i * config.num_workers + j;
            if (position_index < e.last_task_id) {
              size_t last_task_id =
                  worker_queue_next_free_task_pos[next_worker -
                                                  my_first_worker]++;
              st_relaxed_gpu_u64(
                  &config
                       .worker_queues[next_worker][mpk_ring::index<(MPK_RING_INDEX_MASK&1)!=0>(last_task_id,config.per_worker_queue_len)],
                  compute_task_id(iteration_num,
#ifdef MPK_STATIC_DISPATCH_ORDER
                                  mpk_static_dispatch_order[position_index]
#else
                                  position_index
#endif
                                  ));
              // Use st.relaxed to make sure writes to worker_queues is visible
              // to worker CTAs before we increase its last_ready_task_id
              publish_worker_tail(config, next_worker, last_task_id + 1, false);

#ifdef MPK_ENABLE_VERBOSE
              if (sched_id == 0) {
                printf("[%d][SCHD] EVENT_LAUNCH_DEPENDENT_TASKS schd_id(%d) "
                       "iter_num(%llu) task_idx(%llu) "
                       "worker_id(%d) "
                       "worker_last_ready_pos(%llu)"
                       "event_id(%llu)"
                       "event_range(%llu-%llu)\n",
                       config.my_gpu_id,
                       sched_id,
                       iteration_num,
                       position_index,
                       next_worker,
                       last_task_id + 1,
                       cur_event_pos[queue_idx],
                       e.first_task_id,
                       e.last_task_id);
              }
#endif
              next_worker = (next_worker == my_last_worker - 1)
                                ? my_first_worker
                                : next_worker + 1;
            }
          }
        }
      } else {
        TaskId my_first_task = e.first_task_id, my_last_task = e.last_task_id;
        if (e.event_type == EVENT_LAUNCH_MASSIVE_TASKS) {
          // Split event across local schedulers
          assert(sched_id < config.num_local_schedulers);
          get_first_last_ids(e.last_task_id - e.first_task_id,
                             config.num_local_schedulers,
                             sched_id,
                             &my_first_task,
                             &my_last_task);
          my_first_task += e.first_task_id;
          my_last_task += e.first_task_id;
        }
        for (size_t i = my_first_task; i < my_last_task; i++) {
          //  size_t last_task_id = atomicAdd(
          //      &(config.worker_queue_next_free_task_id[next_worker]), 1);
          //  size_t last_task_id = atom_add_release_gpu_u64(
          //     &(config.worker_queue_next_free_task_id[next_worker]), 1);
          size_t last_task_id =
              worker_queue_next_free_task_pos[next_worker - my_first_worker]++;
          st_relaxed_gpu_u64(
              &config.worker_queues[next_worker]
                                   [mpk_ring::index<(MPK_RING_INDEX_MASK&1)!=0>(last_task_id,config.per_worker_queue_len)],
              compute_task_id(iteration_num, i));
          // Use st.relaxed to make sure writes to worker_queues is visible to
          // worker CTAs before we increase its last_ready_task_id
          publish_worker_tail(config, next_worker, last_task_id + 1, false);

#ifdef MPK_ENABLE_VERBOSE
          printf("[%d][SCHD] EXECUTE_TASK schd_id(%d) iter_num(%llu) "
                 "task_idx(%llu) "
                 "worker_id(%d) "
                 "worker_last_ready_pos(%llu)\n",
                 config.my_gpu_id,
                 sched_id,
                 iteration_num,
                 i,
                 next_worker,
                 last_task_id + 1);
#endif
          next_worker = (next_worker == my_last_worker - 1) ? my_first_worker
                                                            : next_worker + 1;
        }
      }
#if defined(MPK_QUEUE_PUBLISH_BATCH) && MPK_QUEUE_PUBLISH_BATCH > 1
      // Flush the partial batch before finishing this launch event.
      for (size_t worker = my_first_worker; worker < my_last_worker; ++worker)
        publish_worker_tail(config, worker,
            worker_queue_next_free_task_pos[worker-my_first_worker], true);
#endif
#if defined(MPK_DYNAMIC_ROLES) && !defined(MPK_SKIP_UNUSED_EPOCH_WORK)
      if (e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {
        assert(iteration_num < config.dynamic_epochs);
        for (size_t worker = my_first_worker; worker < my_last_worker; ++worker)
          st_release_gpu_u64(&config.dynamic_epoch_ends[
              iteration_num * config.num_workers + worker],
              worker_queue_next_free_task_pos[worker-my_first_worker]);
      }
#endif
      cur_event_pos[queue_idx] += 1;
      SM_S_END(6);
    }
  }
}

#ifdef MPK_DYNAMIC_ROLES
#include "dynamic_roles.cuh"
#ifdef MPK_UNIFIED_LENDING
#ifndef MPK_EXPLICIT_WORKER_STATE
#error "Unified lending requires dynamic_state and explicit worker state"
#endif
#ifdef MPK_LEND_CHUNK_ROWS
#include "chunked_lending.cuh"
#else
#include "unified_lending.cuh"
#endif
#endif
#endif

__global__ __launch_bounds__(WORKER_NUM_THREADS,
                             1) void persistent_kernel(RuntimeConfig config) {
  persistent_checker(config);
#ifdef MPK_EXPLICIT_WORKER_STATE
  __shared__ DynamicWorkerShared worker_state;
#endif
#if MPK_STATIC_STREAM_MODE==2
  // Keep the original grid dimensions visible to unchanged tensor task code.
  if(blockIdx.x>=config.num_workers) return;
  SM_W_START(0);
  execute_worker(config,worker_state);
  SM_W_END(0);
#else
#if defined(MPK_DYNAMIC_ROLES) && !defined(MPK_ZERO_STATIC_ENTRY)
  int base_workers = config.num_workers - MPK_LENDING_BLOCKS;
  int scheduler_block = static_cast<int>(blockIdx.x) - base_workers;
  int scheduler_blocks = config.num_local_schedulers / SCHEDULERS_PER_BLOCK;
#ifdef MPK_UNIFIED_LENDING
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
    SM_W_START(0);
    execute_worker(config
#ifdef MPK_EXPLICIT_WORKER_STATE
        , worker_state
#endif
        );
    SM_W_END(0);
  } else if (scheduler_block >= scheduler_blocks - MPK_LENDING_BLOCKS) {
    execute_lending_scheduler(config, scheduler_block, base_workers
#ifdef MPK_EXPLICIT_WORKER_STATE
        , worker_state
#endif
        );
  } else {
    execute_scheduler(config, -(SCHEDULERS_PER_BLOCK * base_workers));
  }
#endif // MPK_UNIFIED_LENDING
#else
  if (blockIdx.x < config.num_workers) {
    SM_W_START(0);
#ifdef MPK_EXPLICIT_WORKER_STATE
    execute_worker(config, worker_state);
#else
    execute_worker(config);
#endif
    SM_W_END(0);
  } else {
    execute_scheduler(config, -(SCHEDULERS_PER_BLOCK * config.num_workers));
  }
#endif
#endif // MPK_STATIC_STREAM_MODE
}

__global__ __launch_bounds__(WORKER_NUM_THREADS,
                             1) void worker_kernel(RuntimeConfig config) {
  worker_checker(config);
  SM_W_START(0);
#ifdef MPK_EXPLICIT_WORKER_STATE
  __shared__ DynamicWorkerShared worker_state;
  execute_worker(config, worker_state);
#else
  execute_worker(config);
#endif
  SM_W_END(0);
}

__global__ void scheduler_kernel(RuntimeConfig config) {
  scheduler_checker(config);
  execute_scheduler(config, 0);
}

template <typename DT>
DT *gpu_malloc(size_t size) {
  void *dst_ptr;
#ifdef USE_NVSHMEM
  dst_ptr = nvshmem_malloc(size);
#else
  cudaMalloc(&dst_ptr, size);
#endif
  return static_cast<DT *>(dst_ptr);
}

void gpu_free(void *ptr) {
#ifdef USE_NVSHMEM
  nvshmem_free(ptr);
#else
  cudaFree(ptr);
#endif
}

// The following function will be generated by the transpiler
static void
    _init_persistent_kernel(std::vector<FullTaskDesc> &all_tasks,
                            std::vector<EventDesc> &all_events,
                            std::vector<TaskId> &first_tasks,
                            int num_gpus,
                            int my_gpu_id,
                            std::map<std::string, void *> const &model_tensors);

static RuntimeConfig global_runtime_config;

// Global model tensors map for runtime tensor lookup
static std::map<std::string, void *> global_model_tensors;
static std::map<std::string, std::pair<void *, size_t>> team24_debug_buffers;

// meta_tensors[0]: step
// meta_tensors[1]: tokens
// meta_tensors[2]: input_tokens
// meta_tensors[3]: output_tokens
// meta_tensors[4]: new_tokens_nums
// meta_tensors[5]: prompt_length
// meta_tensors[6]: qo_indptr_buffer
// meta_tensors[7]: paged_kv_indptr_buffer
// meta_tensors[8]: paged_kv_indices_buffer
// meta_tensors[9]: paged_kv_last_page_len_buffer
// meta_tensors[10]: paged_kv_indices_snapshot
// MODE_ONLINE_PINNED only (indices 11..22):
// meta_tensors[11]: pinned_req_ready
// meta_tensors[12]: pinned_req_request_id
// meta_tensors[13]: pinned_req_prompt_len
// meta_tensors[14]: pinned_req_initial_step
// meta_tensors[15]: pinned_comp_ready
// meta_tensors[16]: pinned_comp_request_id
// meta_tensors[17]: pinned_comp_buffer_row
// meta_tensors[18]: pinned_comp_final_step
// meta_tensors[19]: pinned_shutdown
// meta_tensors[20]: pinned_step
// meta_tensors[21]: pinned_inbox_tokens
// meta_tensors[22]: pinned_rid_at_row

extern "C" void init_request_resources() {
  init_kernel<<<dim3(1, 1, 1), dim3(INIT_NUM_THREADS, 1, 1)>>>(
      global_runtime_config);
  cudaStreamSynchronize(NULL);
}

extern "C" void
    init_persistent_kernel(std::vector<void *> meta_tensors,
                           void *profiler_buffer,
                           int my_rank,
                           int num_workers,
                           int num_local_schedulers,
                           int num_remote_schedulers,
                           int max_seq_length,
                           int total_num_requests,
                           long long eos_token_id,
                           int allocate_nvshmem_teams,
                           std::vector<std::string> model_tensor_names,
                           std::vector<void *> model_tensor_ptrs,
                           std::vector<int> kv_group_block_sizes,
                           std::vector<int> kv_group_window_sizes) {
  assert(num_local_schedulers > 0 &&
         num_local_schedulers % SCHEDULERS_PER_BLOCK == 0);

  // Build global model tensors map from parallel vectors
  assert(model_tensor_names.size() == model_tensor_ptrs.size());
  global_model_tensors.clear();
  for (size_t i = 0; i < model_tensor_names.size(); i++) {
    global_model_tensors[model_tensor_names[i]] = model_tensor_ptrs[i];
  }
  // meta_tensors[0..6] are always required.
  // meta_tensors[7 .. 7+MPK_NUM_KV_GROUPS*4-1]: per-group KV buffers,
  //   interleaved as [indptr, indices, last_page_len, snapshot] × G groups.
  // meta_tensors[7+G*4 .. +11]: pinned ring pointers (MODE_ONLINE_PINNED only,
  //   passed as CPU-side void* from Python's pinned tensors)
  size_t expected_num_meta = 7 + MPK_NUM_KV_GROUPS * 4;
#if defined(MODE_ONLINE_PINNED)
  expected_num_meta += 12;
#endif
#ifdef MPK_KV_EVENT_LOG
  expected_num_meta += 1;
#endif
  assert(meta_tensors.size() == expected_num_meta);
  global_runtime_config.step = static_cast<int *>(meta_tensors[0]);
  global_runtime_config.tokens = static_cast<long long *>(meta_tensors[1]);
  global_runtime_config.input_tokens =
      static_cast<long long *>(meta_tensors[2]);
  global_runtime_config.output_tokens =
      static_cast<long long *>(meta_tensors[3]);
  global_runtime_config.new_token_nums = static_cast<int *>(meta_tensors[4]);
  global_runtime_config.prompt_length = static_cast<int *>(meta_tensors[5]);
  global_runtime_config.qo_indptr_buffer = static_cast<int *>(meta_tensors[6]);
  // Per-group logical block sizes (tokens per page)
  assert(kv_group_block_sizes.size() == (size_t)MPK_NUM_KV_GROUPS);
  assert(kv_group_window_sizes.size() == (size_t)MPK_NUM_KV_GROUPS);
  for (int g = 0; g < MPK_NUM_KV_GROUPS; g++) {
    int base = 7 + g * 4;
    global_runtime_config.paged_kv_indptr_buffer[g] =
        static_cast<int *>(meta_tensors[base + 0]);
    global_runtime_config.paged_kv_indices_buffer[g] =
        static_cast<int *>(meta_tensors[base + 1]);
    global_runtime_config.paged_kv_last_page_len_buffer[g] =
        static_cast<int *>(meta_tensors[base + 2]);
    global_runtime_config.paged_kv_indices_snapshot[g] =
        static_cast<int *>(meta_tensors[base + 3]);
    global_runtime_config.kv_group_block_sizes[g] = kv_group_block_sizes[g];
    global_runtime_config.kv_group_window_sizes[g] = kv_group_window_sizes[g];
  }
#if defined(MODE_ONLINE_PINNED)
  {
    // Group buffers occupy [7, 7 + 4*MPK_NUM_KV_GROUPS); the pinned-ring
    // buffers start right after, so their base floats with the group count.
    int pbase = 7 + MPK_NUM_KV_GROUPS * 4;
    global_runtime_config.pinned_req_ready =
        static_cast<int32_t volatile *>(meta_tensors[pbase + 0]);
    global_runtime_config.pinned_req_request_id =
        static_cast<int32_t *>(meta_tensors[pbase + 1]);
    global_runtime_config.pinned_req_prompt_len =
        static_cast<int32_t *>(meta_tensors[pbase + 2]);
    global_runtime_config.pinned_req_initial_step =
        static_cast<int32_t *>(meta_tensors[pbase + 3]);
    global_runtime_config.pinned_comp_ready =
        static_cast<int32_t volatile *>(meta_tensors[pbase + 4]);
    global_runtime_config.pinned_comp_request_id =
        static_cast<int32_t *>(meta_tensors[pbase + 5]);
    global_runtime_config.pinned_comp_buffer_row =
        static_cast<int32_t *>(meta_tensors[pbase + 6]);
    global_runtime_config.pinned_comp_final_step =
        static_cast<int32_t *>(meta_tensors[pbase + 7]);
    global_runtime_config.pinned_shutdown =
        static_cast<int32_t volatile *>(meta_tensors[pbase + 8]);
    global_runtime_config.pinned_step =
        static_cast<int32_t volatile *>(meta_tensors[pbase + 9]);
    global_runtime_config.pinned_inbox_tokens =
        static_cast<int64_t *>(meta_tensors[pbase + 10]);
    global_runtime_config.pinned_rid_at_row =
        static_cast<int32_t volatile *>(meta_tensors[pbase + 11]);
  }
#endif
#ifdef MPK_KV_EVENT_LOG
  global_runtime_config.kv_event_log =
      static_cast<int *>(meta_tensors[meta_tensors.size() - 1]);
#endif
  global_runtime_config.num_workers = num_workers;
  global_runtime_config.num_local_schedulers = num_local_schedulers;
  global_runtime_config.num_remote_schedulers = num_remote_schedulers;
  global_runtime_config.max_seq_length = max_seq_length;
  global_runtime_config.eos_token_id = eos_token_id;
  global_runtime_config.profiler_buffer = profiler_buffer;
  int num_schedulers = num_local_schedulers + num_remote_schedulers;

  // Initialize nvshmem
  cudaSetDevice(my_rank);
  // Increase printf FIFO to avoid losing debug messages from device.
  cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 128 * 1024 * 1024);

#ifdef USE_NVSHMEM
  MPI_Comm mpi_comm = MPI_COMM_WORLD;
  nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
  attr.mpi_comm = &mpi_comm;
  nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);
  nvshmem_barrier_all();
  int mype = nvshmem_my_pe();
  int npes = nvshmem_n_pes();
  printf("MPK: Rank%d is Ready. Worldsize=%d\n", mype, npes);

  // Create nvshmem teams
  if (allocate_nvshmem_teams > 0) {
    int num_teams = allocate_nvshmem_teams;
    printf("MPK: Rank%d is allocating %d nvshmem teams. The more gpus "
           "involved, the longer this takes.\n",
           mype,
           num_teams);
    std::vector<nvshmem_team_t> teams_host(num_teams);
    for (int i = 0; i < num_teams; i++) {
      NVSHMEM_CHECK(nvshmem_team_split_strided(
          NVSHMEM_TEAM_WORLD, 0, 1, npes, nullptr, 0, &teams_host[i]));
      if (mype == 0) {
        printf("MPK: Creating nvshmem team %d/%d, idx %d\n",
               i + 1,
               num_teams,
               teams_host[i]);
      }
    }
    global_runtime_config.nvshmem_teams =
        gpu_malloc<nvshmem_team_t>(num_teams * sizeof(nvshmem_team_t));
    cudaMemcpy(global_runtime_config.nvshmem_teams,
               teams_host.data(),
               num_teams * sizeof(nvshmem_team_t),
               cudaMemcpyHostToDevice);
    printf("MPK: Rank%d finished allocating nvshmem teams\n", mype);
  }
#else  // USE_NVSHMEM
  int mype = 0;
  int npes = 1;
#endif // USE_NVSHMEM

#if defined(MODE_OFFLINE) || defined(MODE_ONLINE) || defined(MODE_ONLINE_PINNED)
  global_runtime_config.request_ids =
      gpu_malloc<int>(sizeof(int) * (MPK_MAX_NUM_BATCHED_REQUESTS + 1));
#if !defined(MODE_ONLINE_PINNED)
  global_runtime_config.next_request_id = gpu_malloc<int>(sizeof(int));
#endif
  global_runtime_config.page_queue =
      gpu_malloc<int>(MPK_MAX_NUM_PAGES * sizeof(int));
  global_runtime_config.page_queue_head = gpu_malloc<int>(sizeof(int));
  global_runtime_config.page_queue_tail = gpu_malloc<int>(sizeof(int));
  global_runtime_config.total_num_requests = total_num_requests;
#if defined(MODE_ONLINE_PINNED)
  // GPU-private ring cursors; never accessed by CPU.
  global_runtime_config.gpu_req_head = gpu_malloc<int32_t>(sizeof(int32_t));
  global_runtime_config.gpu_comp_tail = gpu_malloc<int32_t>(sizeof(int32_t));
  // Free row pool (GPU device memory)
  global_runtime_config.request_rids =
      gpu_malloc<int>(sizeof(int) * MPK_MAX_NUM_BATCHED_REQUESTS);
  global_runtime_config.free_rows =
      gpu_malloc<int>(sizeof(int) * MPK_MAX_NUM_BATCHED_REQUESTS);
  global_runtime_config.free_row_top = gpu_malloc<int>(sizeof(int));
#endif
#endif
  // 136-worker B200 runs can temporarily outpace the default queue depth on
  // the "fast" schedulers that only feed 2 workers. Doubling the queue keeps
  // those runs from overflowing while preserving the same scheduling model.
  // MoE m-split (grid_dim.y>1) multiplies per-worker dispatch count — w2 at
  // Y=14 adds ~28 tasks per worker per MoE layer per iter, so 2048 is not
  // enough at 21 layers × multiple iters. Bump to 8192.
  global_runtime_config.per_worker_queue_len = 8192;
  global_runtime_config.per_sched_queue_len = 4096;
#if MPK_RING_INDEX_MASK
  if(!mpk_ring::power_of_two(global_runtime_config.per_worker_queue_len) ||
     !mpk_ring::power_of_two(global_runtime_config.per_sched_queue_len))
    throw std::invalid_argument("Ring masking requires power-of-two queue capacities");
#endif
  global_runtime_config.num_gpus = npes;
  global_runtime_config.my_gpu_id = mype;
  global_runtime_config.num_graphs = 1;
  global_runtime_config.split_worker_scheduler = (npes == 1);
#ifdef MPK_GPU_LOCAL_POLL
#if MPK_QUEUE_POLICY != 0 || !defined(MODE_OFFLINE)
#error "GPU-local dependency polling experiment requires offline FIFO"
#endif
  if (npes < 2 || total_num_requests != 1)
    throw std::invalid_argument("GPU-local polling experiment supports one offline multi-GPU request");
#endif
#ifdef MPK_QUEUE_PUBLISH_BATCH
#if MPK_QUEUE_POLICY != 0
#error "Single-writer publication experiment requires FIFO worker queues"
#endif
  if (npes < 2 || num_remote_schedulers != 0)
    throw std::invalid_argument("queue publication experiment requires multi-GPU local schedulers");
#endif
#if defined(MPK_DYNAMIC_ROLES) || defined(MPK_HIERARCHICAL)
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM)
#error "Runtime alternatives support multi-GPU offline mode only"
#endif
#if MPK_QUEUE_POLICY != 0
#error "Runtime alternatives require FIFO worker execution"
#endif
  if (npes < 2 || total_num_requests != 1 || num_remote_schedulers != 0)
    throw std::invalid_argument("runtime alternatives require one offline request and local schedulers");
#endif

  std::vector<FullTaskDesc> all_fulltasks;
  std::vector<EventDesc> all_events;
  std::vector<TaskId> first_tasks;
  _init_persistent_kernel(
      all_fulltasks, all_events, first_tasks, npes, mype, global_model_tensors);
#ifdef MPK_SINGLE_LOCAL_QUEUE
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM) || MPK_QUEUE_POLICY!=0
#error "Single-queue experiment supports multi-GPU offline FIFO only"
#endif
  if (npes<2 || total_num_requests!=1 || num_remote_schedulers!=0)
    throw std::invalid_argument("Single-queue experiment requires only local schedulers and one offline request");
  for (auto const &event:all_events) {
    if (event.event_type!=EVENT_EMPTY && event.event_type!=EVENT_LAUNCH_DEPENDENT_TASKS &&
        event.event_type!=EVENT_END_OF_TASK_GRAPH && event.event_type!=EVENT_TERMINATION)
      throw std::invalid_argument("Unsupported single-queue experiment event type");
  }
#endif
#if MPK_STATIC_STREAM_MODE>0
  if(npes!=4 || total_num_requests!=1 || num_workers!=100 || num_local_schedulers!=32 || num_remote_schedulers!=0 || all_fulltasks.size()!=29948 || all_events.size()<3)
    throw std::invalid_argument("Static streams currently require the audited fixed TP4 graph and 100/32 worker/scheduler partition");
  if(all_fulltasks[0].task_type!=TASK_TERMINATE || all_fulltasks[1].task_type!=TASK_BEGIN_TASK_GRAPH || all_events[0].event_type!=EVENT_TERMINATION || all_events[1].event_type!=EVENT_LAUNCH_DEPENDENT_TASKS || all_events[1].num_triggers!=1 || all_events[1].first_task_id!=2 || all_events[1].last_task_id!=all_fulltasks.size() || all_events.back().event_type!=EVENT_END_OF_TASK_GRAPH || all_events.back().num_triggers!=1)
    throw std::invalid_argument("Static stream control events differ from audited protocol");
  if((all_fulltasks.back().trigger_event&0xffffffffull)!=all_events.size()-1 || ((all_fulltasks.back().trigger_event>>32)&0xffffull)!=static_cast<unsigned>(mype) || (all_fulltasks.back().trigger_event&0x1e00000000000000ull))
    throw std::invalid_argument("Static streams require the audited final local END producer");
  for(size_t i=2;i+1<all_events.size();++i)
    if(all_events[i].event_type!=EVENT_EMPTY) throw std::invalid_argument("Static streams support only one full-graph root launch and one end event");
#endif
#if defined(MPK_SKIP_UNUSED_EPOCH_WORK) && (!defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0)
#error "Epoch-work ablation requires the zero-lending identity control"
#endif
#if defined(MPK_DYNAMIC_ROLES) || defined(MPK_HIERARCHICAL)
  for (auto const &event : all_events) {
    if (event.event_type != EVENT_EMPTY && event.event_type != EVENT_LAUNCH_DEPENDENT_TASKS &&
        event.event_type != EVENT_END_OF_TASK_GRAPH && event.event_type != EVENT_TERMINATION)
      throw std::invalid_argument("runtime experiment encountered unsupported event type");
  }
#endif
#ifdef MPK_DYNAMIC_ROLES
  int scheduler_blocks = num_local_schedulers / SCHEDULERS_PER_BLOCK;
#ifdef MPK_ALLOW_ZERO_LENDING
  static_assert(MPK_LENDING_BLOCKS==0,"Identity control requires zero lenders");
  constexpr int minimum_lending=0;
#else
  constexpr int minimum_lending=1;
#endif
  if (MPK_LENDING_BLOCKS < minimum_lending || MPK_LENDING_BLOCKS >= scheduler_blocks ||
      num_workers - MPK_LENDING_BLOCKS < 1 || num_workers < num_local_schedulers)
    throw std::invalid_argument("invalid scheduler lending configuration");
  global_runtime_config.dynamic_epochs = static_cast<unsigned>(max_seq_length) + 1;
#ifdef MPK_LEND_CHUNK_ROWS
  static_assert(MPK_LEND_CHUNK_ROWS>0);
  size_t launch_count=0, launch_tasks=0;
  for (auto const &event:all_events) {
    if (event.event_type==EVENT_LAUNCH_DEPENDENT_TASKS) {
      ++launch_count;
      if (event.first_task_id!=2 || event.last_task_id!=all_fulltasks.size())
        throw std::invalid_argument("chunked lending requires one full-graph launch");
      launch_tasks=event.last_task_id-event.first_task_id;
    }
  }
  if (launch_count!=1 || launch_tasks==0)
    throw std::invalid_argument("chunked lending requires one nonempty graph launch");
  size_t lender_sid=(scheduler_blocks-MPK_LENDING_BLOCKS)*SCHEDULERS_PER_BLOCK;
  size_t partition_q=num_workers/num_local_schedulers, partition_r=num_workers%num_local_schedulers;
  size_t lender_start=lender_sid<partition_r ? (partition_q+1)*lender_sid : partition_q*lender_sid+partition_r;
  if (static_cast<unsigned long long>(num_workers-MPK_LENDING_BLOCKS)<lender_start)
    throw std::invalid_argument("borrowed queues must be owned by lending schedulers");
  size_t launch_rows=(launch_tasks+num_workers-1)/num_workers;
  global_runtime_config.dynamic_chunks_per_epoch=
      static_cast<unsigned>((launch_rows+MPK_LEND_CHUNK_ROWS-1)/MPK_LEND_CHUNK_ROWS);
  global_runtime_config.dynamic_chunk_ends=gpu_malloc<unsigned long long>(
      static_cast<size_t>(global_runtime_config.dynamic_epochs)*
      global_runtime_config.dynamic_chunks_per_epoch*num_workers*sizeof(unsigned long long));
#endif
  global_runtime_config.dynamic_epoch_ends = gpu_malloc<unsigned long long>(
      global_runtime_config.dynamic_epochs * num_workers * sizeof(unsigned long long));
  global_runtime_config.dynamic_worker_read_pos = gpu_malloc<unsigned long long>(
      num_workers * sizeof(unsigned long long));
  global_runtime_config.dynamic_role_stats = gpu_malloc<unsigned long long>(
      2 * num_workers * sizeof(unsigned long long));
#endif
#ifdef MPK_HIERARCHICAL
  global_runtime_config.hierarchy_arrivals = gpu_malloc<unsigned long long>(npes * sizeof(unsigned long long));
  global_runtime_config.hierarchy_release = gpu_malloc<unsigned long long>(sizeof(unsigned long long));
  global_runtime_config.hierarchy_stats = gpu_malloc<unsigned long long>(2 * sizeof(unsigned long long));
#endif
#if MPK_QUEUE_POLICY == 2
  std::vector<mirage::queue_policy::Dependency> priority_deps;
  priority_deps.reserve(all_fulltasks.size());
  auto local_event_index = [&](EventId event) -> int {
    if (event == EVENT_INVALID_ID || (event & EVENT_NVSHMEM_TAG) != 0 ||
        ((event >> 32) & 0xffff) != static_cast<size_t>(mype)) return -1;
    size_t index = event & 0xffffffff;
    if (index >= all_events.size())
      throw std::invalid_argument("priority event index outside runtime graph");
    // Graph-launch/end/termination events connect iterations, not the local DAG.
    if (all_events[index].event_type != EVENT_EMPTY) return -1;
    return static_cast<int>(index);
  };
  for (auto const &task : all_fulltasks) {
    if (static_cast<int>(task.task_type) < 100) {
      priority_deps.push_back({-1, -1});
    } else {
      priority_deps.push_back({local_event_index(task.dependent_event),
                               local_event_index(task.trigger_event)});
    }
  }
  auto priorities = mirage::queue_policy::downstream_priorities(
      priority_deps, static_cast<int>(all_events.size()));
  global_runtime_config.task_priorities =
      gpu_malloc<int>(priorities.size() * sizeof(int));
  cudaMemcpy(global_runtime_config.task_priorities, priorities.data(),
             priorities.size() * sizeof(int), cudaMemcpyHostToDevice);
#endif
#if MPK_QUEUE_POLICY == 3
#if !defined(MODE_OFFLINE)
#error "published_bitmap currently supports offline mode only"
#endif
  if (total_num_requests != 1 || MPK_MAX_NUM_BATCHED_REQUESTS != 1)
    throw std::invalid_argument("published_bitmap currently supports one offline request");
  global_runtime_config.ready_words_per_epoch = (all_events.size() + 63) / 64;
  global_runtime_config.ready_epochs = static_cast<unsigned>(max_seq_length) + 1;
  global_runtime_config.ready_event_bits = gpu_malloc<unsigned long long>(
      global_runtime_config.ready_words_per_epoch *
      global_runtime_config.ready_epochs * sizeof(unsigned long long));
#endif
#ifdef MPK_FAST_EMPTY_SIGNALS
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
  for (auto const &ft : all_fulltasks) {
    TaskDesc task_desc(ft);
    // if (ft.task_type == TASK_PAGED_ATTENTION_SPLIT_KV_SM100 || ft.task_type
    // == TASK_PAGED_ATTENTION_SPLIT_KV_MERGE_SM100) {
    //   printf("ft.kv_idx %d\n", ft.kv_idx);
    //   printf("ft.merge_task_offset %d\n", ft.merge_task_offset);
    // }
    all_tasks.push_back(task_desc);
  }

  // Initialize worker queue last task id
  // Each worker now maintains a local and a remote worker queue
  global_runtime_config.worker_queue_last_ready_task_id =
      gpu_malloc<unsigned long long int>((num_workers * 2) *
                                         sizeof(unsigned long long int));
  // std::vector<unsigned long long int> host_worker_queue_last_task_id;
  // for (int i = 0; i < 2 * num_workers; i++) {
  //   host_worker_queue_last_task_id.push_back(0);
  // }
  // cudaMemcpy(global_runtime_config.worker_queue_last_ready_task_id,
  //            host_worker_queue_last_task_id.data(),
  //            (num_workers * 2) * sizeof(unsigned long long int),
  //            cudaMemcpyHostToDevice);
  //  Initialize scheduler queue last event id
  //  We maintain one extra scheduler queue for the global scheduler
  global_runtime_config.sched_queue_last_ready_event_id =
      gpu_malloc<unsigned long long int>((num_schedulers + 1) *
                                         sizeof(unsigned long long int));
  global_runtime_config.sched_queue_next_free_event_id =
      gpu_malloc<unsigned long long int>((num_schedulers + 1) *
                                         sizeof(unsigned long long int));

  // std::vector<unsigned long long int> host_sched_queue_last_event_id;
  // for (int i = 0; i < (num_schedulers + 1); i++) {
  //   host_sched_queue_last_event_id.push_back(0);
  // }
  // cudaMemcpy(global_runtime_config.sched_queue_last_ready_event_id,
  //            host_sched_queue_last_event_id.data(),
  //            (num_schedulers + 1) * sizeof(unsigned long long int),
  //            cudaMemcpyHostToDevice);
  // cudaMemcpy(global_runtime_config.sched_queue_next_free_event_id,
  //            host_sched_queue_last_event_id.data(),
  //            (num_schedulers + 1) * sizeof(unsigned long long int),
  //            cudaMemcpyHostToDevice);
  //  Initialize all event counters
  global_runtime_config.all_event_counters =
      gpu_malloc<EventCounter>(all_events.size() * sizeof(EventCounter));
  global_runtime_config.all_event_num_triggers =
      gpu_malloc<int>(all_events.size() * sizeof(int));
  std::vector<int> host_all_event_counters;
  for (size_t i = 0; i < all_events.size(); i++) {
    host_all_event_counters.push_back(all_events.at(i).num_triggers);
  }
  cudaMemcpy(global_runtime_config.all_event_num_triggers,
             host_all_event_counters.data(),
             all_events.size() * sizeof(int),
             cudaMemcpyHostToDevice);
  // cudaMemset(global_runtime_config.all_event_counters,
  //            0,
  //            all_events.size() * sizeof(EventCounter));
  //  Initialize all tasks
  fprintf(stderr,
          "[MPK INIT] Total tasks: %zu, Total events: %zu\n",
          all_tasks.size(),
          all_events.size());
  global_runtime_config.all_tasks =
      gpu_malloc<TaskDesc>(all_tasks.size() * sizeof(TaskDesc));
  cudaMemcpy(global_runtime_config.all_tasks,
             all_tasks.data(),
             all_tasks.size() * sizeof(TaskDesc),
             cudaMemcpyHostToDevice);
  // Initialize all events
#ifdef MPK_LOCAL_REDUCE_READY
  // TensorDesc.base_ptr already includes the generated tensor slice offset.
  std::vector<EventId> local_dependencies(all_fulltasks.size(), EVENT_INVALID_ID);
  std::map<void *, size_t> latest_local_writer;
  for (size_t task = 0; task < all_fulltasks.size(); ++task) {
    auto const &current = all_fulltasks[task];
    if (current.task_type == TASK_REDUCE) {
      if (current.num_inputs < 2)
        throw std::runtime_error("local-ready reduction lacks local/remote inputs");
      auto const &input = current.inputs[0];
      auto found = latest_local_writer.find(input.base_ptr);
      if (found == latest_local_writer.end())
        throw std::runtime_error("local-ready reduction has no preceding local writer");
      auto const &producer = all_fulltasks[found->second];
      if (producer.num_outputs < 1 || producer.outputs[0].base_ptr != input.base_ptr)
        throw std::runtime_error("local-ready local writer output-0 pointer mismatch");
      auto const &output = producer.outputs[0];
      if (input.num_dims != 2 || output.num_dims != 2 ||
          input.data_type != 941 || output.data_type != 941 ||
          input.dim[0] != output.dim[0] || input.dim[1] != output.dim[1] ||
          input.stride[0] != output.stride[0] || input.stride[1] != output.stride[1] ||
          input.stride[1] != 1)
        throw std::runtime_error("local-ready local producer BF16 shape/stride mismatch");
      EventId event = producer.trigger_event;
      if (event == EVENT_INVALID_ID || (event & EVENT_NVSHMEM_TAG) != 0 ||
          ((event >> 32) & 0xffff) != static_cast<size_t>(mype) ||
          (event & 0xffffffff) >= all_events.size() ||
          all_events[event & 0xffffffff].num_triggers <= 0)
        throw std::runtime_error("local-ready producer event is not a valid own-GPU completion");
      local_dependencies[task] = event;
    }
    // Sends write a remote GPU's symmetric buffer, not a local producer tile.
    if (current.task_type != TASK_NVSHMEM_ALLGATHER_STRIDED_PUT) {
      for (int output = 0; output < current.num_outputs; ++output)
        if (current.outputs[output].base_ptr != nullptr)
          latest_local_writer[current.outputs[output].base_ptr] = task;
    }
  }
#if defined(MPK_SINGLE_PRODUCER_STORE) || MPK_TRIGGER_METADATA_MODE==2
  if(npes<2 || total_num_requests!=1 || num_remote_schedulers!=0)
    throw std::invalid_argument("Single-store experiment requires one offline multi-GPU request");
  host_single_producer_store_count=mpk_single_store::validate(all_fulltasks,all_events,local_dependencies,mype);
  if(host_single_producer_store_count==0)throw std::invalid_argument("No proven single-producer events");
#endif
  size_t local_dependency_bytes = local_dependencies.size() * sizeof(EventId);
  global_runtime_config.local_reduce_dependencies = gpu_malloc<EventId>(local_dependency_bytes);
  CUDA_CHECK(cudaMemcpy(global_runtime_config.local_reduce_dependencies,
                        local_dependencies.data(), local_dependency_bytes,
                        cudaMemcpyHostToDevice));
#endif
  global_runtime_config.num_events = (int)all_events.size();
  global_runtime_config.all_events =
      gpu_malloc<EventDesc>(all_events.size() * sizeof(EventDesc));
  cudaMemcpy(global_runtime_config.all_events,
             all_events.data(),
             all_events.size() * sizeof(EventDesc),
             cudaMemcpyHostToDevice);
  // Initialize worker queues
  {
    std::vector<TaskId *> host_worker_queues;
    for (int i = 0; i < (num_workers * 2); i++) {
      TaskId *worker_queue = gpu_malloc<TaskId>(
          global_runtime_config.per_worker_queue_len * sizeof(TaskId));
      host_worker_queues.push_back(worker_queue);
    }
    global_runtime_config.worker_queues =
        gpu_malloc<TaskId *>((num_workers * 2) * sizeof(TaskId *));
    cudaMemcpy(global_runtime_config.worker_queues,
               host_worker_queues.data(),
               (num_workers * 2) * sizeof(TaskId *),
               cudaMemcpyHostToDevice);
  }
  // Initialize scheduler queues
  {
    std::vector<EventId *> host_sched_queues;
    for (int i = 0; i < (num_schedulers + 1); i++) {
      EventId *sched_queue = gpu_malloc<EventId>(
          global_runtime_config.per_sched_queue_len * sizeof(EventId));
      host_sched_queues.push_back(sched_queue);
    }
    global_runtime_config.sched_queues =
        gpu_malloc<EventId *>((num_schedulers + 1) * sizeof(EventId *));
    cudaMemcpy(global_runtime_config.sched_queues,
               host_sched_queues.data(),
               (num_schedulers + 1) * sizeof(EventId *),
               cudaMemcpyHostToDevice);
  }
  // Initialize first tasks
  {
    global_runtime_config.first_tasks =
        gpu_malloc<TaskId>(first_tasks.size() * sizeof(TaskId));
    cudaMemcpy(global_runtime_config.first_tasks,
               first_tasks.data(),
               first_tasks.size() * sizeof(TaskId),
               cudaMemcpyHostToDevice);
  }

  // Set configuration for kernels
  cudaFuncSetAttribute(worker_kernel,
                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                       MAX_DYNAMIC_SHARED_MEMORY_SIZE);
  cudaFuncSetAttribute(
      scheduler_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);
  cudaFuncSetAttribute(persistent_kernel,
                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                       MAX_DYNAMIC_SHARED_MEMORY_SIZE);
  // Create worker and scheduler streams
  cudaStreamCreateWithFlags(&global_runtime_config.worker_stream,
                            cudaStreamNonBlocking);
  cudaStreamCreateWithFlags(&global_runtime_config.scheduler_stream,
                            cudaStreamNonBlocking);
  // Create events
  cudaEventCreateWithFlags(&global_runtime_config.prepare_done_event,
                           cudaEventDisableTiming);
#ifdef MODE_OFFLINE
  cudaEventCreateWithFlags(&global_runtime_config.worker_done_event,
                           cudaEventDisableTiming);
  cudaEventCreateWithFlags(&global_runtime_config.scheduler_done_event,
                           cudaEventDisableTiming);
#endif

  init_request_resources();
#ifdef USE_NVSHMEM
  // Add a global barrier for all init_kernel to complete
  nvshmem_barrier_all();
#endif
}

// Entry point for C/C++
// TODO: change launch config
extern "C" void launch_persistent_kernel(cudaStream_t default_stream) {
  // int device;
  // cudaGetDevice(&device);
  // int sm_count;
  // cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
  //  Prepare next persistent kernel by resetting queue pointers
  {
    int end_of_task_graph_event_pos = global_runtime_config.num_events - 1;
    prepare_kernel<<<dim3(global_runtime_config.num_workers, 1, 1),
                     dim3(128, 1, 1),
                     0 /*smem*/,
                     default_stream>>>(global_runtime_config,
                                       end_of_task_graph_event_pos);
    // cudaStreamSynchronize(NULL);
    cudaEventRecord(global_runtime_config.prepare_done_event, default_stream);
    // cudaDeviceSynchronize();
#ifdef USE_NVSHMEM
#if defined(MPK_HIERARCHICAL) || defined(MPK_SYNC_PREPARE)
    // Complete each GPU's initialization before the host-wide barrier permits
    // any peer to start a kernel that can publish remote signals.
    cudaError_t prepare_error = cudaStreamSynchronize(default_stream);
    if (prepare_error != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(prepare_error));
#endif
    nvshmem_barrier_all();
#endif
  }
  int num_schedulers = global_runtime_config.num_local_schedulers +
                       global_runtime_config.num_remote_schedulers;
  if (global_runtime_config.split_worker_scheduler) {
    printf("worker kernel & scheduler kernel\n");
    printf("smem size: %d\n", MAX_DYNAMIC_SHARED_MEMORY_SIZE);

    cudaStreamWaitEvent(global_runtime_config.worker_stream,
                        global_runtime_config.prepare_done_event,
                        0);
    cudaStreamWaitEvent(global_runtime_config.scheduler_stream,
                        global_runtime_config.prepare_done_event,
                        0);

    // The split kernel does not support NVSHMEM because
    // nvshmemx_collective_launch launches kernels sequentially, which blocks
    // the interaction between the worker kernel and the scheduler kernel
    worker_kernel<<<dim3(global_runtime_config.num_workers, 1, 1),
                    dim3(WORKER_NUM_THREADS, 1, 1),
                    MAX_DYNAMIC_SHARED_MEMORY_SIZE /*smem*/,
                    global_runtime_config.worker_stream>>>(
        global_runtime_config);

    // Pack scheduler warps into blocks so they leave enough SMs for workers,
    // even when CUDA starts the schedulers before the workers.
    scheduler_kernel<<<
        dim3(global_runtime_config.num_local_schedulers / SCHEDULERS_PER_BLOCK,
             1,
             1),
        dim3(32 * SCHEDULERS_PER_BLOCK, 1, 1),
        0 /*smem*/,
        global_runtime_config.scheduler_stream>>>(global_runtime_config);

#ifdef MODE_OFFLINE
    cudaEventRecord(global_runtime_config.worker_done_event,
                    global_runtime_config.worker_stream);
    cudaEventRecord(global_runtime_config.scheduler_done_event,
                    global_runtime_config.scheduler_stream);

    cudaStreamWaitEvent(
        default_stream, global_runtime_config.worker_done_event, 0);
    cudaStreamWaitEvent(
        default_stream, global_runtime_config.scheduler_done_event, 0);
#endif
    printf("Finished Launching Persistent Kernel (Async)\n");
  } else {
    printf("a single persistent kernel\n");
    int num_sms_to_use = global_runtime_config.num_workers +
                         num_schedulers / SCHEDULERS_PER_BLOCK;
#ifdef MPK_DYNAMIC_ROLES
    num_sms_to_use -= MPK_LENDING_BLOCKS;
#endif
#ifdef USE_NVSHMEM
    void *args[] = {&global_runtime_config};
    int collective_launch_status = nvshmemx_collective_launch((void const *)persistent_kernel,
                               dim3(num_sms_to_use, 1, 1),
                               dim3(SINGLE_KERNEL_NUM_THREADS, 1, 1),
                               args,
                               MAX_DYNAMIC_SHARED_MEMORY_SIZE /*sharedmem*/,
                               0 /*stream*/);
    if (collective_launch_status != 0)
      throw std::runtime_error("NVSHMEM collective persistent-kernel launch failed");
#else
    persistent_kernel<<<dim3(num_sms_to_use, 1, 1),
                        dim3(SINGLE_KERNEL_NUM_THREADS, 1, 1),
                        MAX_DYNAMIC_SHARED_MEMORY_SIZE /*smem*/>>>(
        global_runtime_config);
#endif
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
      printf("CUDA kernel launch error: %s\n", cudaGetErrorString(err));
    }
    printf("Finished Launch Persistent Kernel\n");
  }
}

extern "C" cudaError_t wait_persistent_kernel() {
  if (!global_runtime_config.split_worker_scheduler) {
    return cudaSuccess;
  }
  cudaError_t worker_err =
      cudaStreamSynchronize(global_runtime_config.worker_stream);
  cudaError_t scheduler_err =
      cudaStreamSynchronize(global_runtime_config.scheduler_stream);
  return worker_err != cudaSuccess ? worker_err : scheduler_err;
}

extern "C" void finalize_persistent_kernel() {
  gpu_free(global_runtime_config.worker_queue_last_ready_task_id);
  gpu_free(global_runtime_config.sched_queue_last_ready_event_id);
  gpu_free(global_runtime_config.sched_queue_next_free_event_id);
  gpu_free(global_runtime_config.all_event_counters);
#if MPK_QUEUE_POLICY == 3
  gpu_free(global_runtime_config.ready_event_bits);
#endif
  gpu_free(global_runtime_config.all_event_num_triggers);
  gpu_free(global_runtime_config.all_tasks);
#ifdef MPK_LOCAL_REDUCE_READY
  gpu_free(global_runtime_config.local_reduce_dependencies);
#endif
#ifdef MPK_DYNAMIC_ROLES
  gpu_free(global_runtime_config.dynamic_epoch_ends);
#ifdef MPK_LEND_CHUNK_ROWS
  gpu_free(global_runtime_config.dynamic_chunk_ends);
#endif
  gpu_free(global_runtime_config.dynamic_worker_read_pos);
  gpu_free(global_runtime_config.dynamic_role_stats);
#endif
#ifdef MPK_HIERARCHICAL
  gpu_free(global_runtime_config.hierarchy_arrivals);
  gpu_free(global_runtime_config.hierarchy_release);
  gpu_free(global_runtime_config.hierarchy_stats);
#endif
#if MPK_QUEUE_POLICY == 2
  gpu_free(global_runtime_config.task_priorities);
#endif
  gpu_free(global_runtime_config.all_events);
#if defined(MODE_OFFLINE) || defined(MODE_ONLINE) || defined(MODE_ONLINE_PINNED)
#if !defined(MODE_ONLINE_PINNED)
  gpu_free(global_runtime_config.next_request_id);
#endif
  gpu_free(global_runtime_config.request_ids);
  gpu_free(global_runtime_config.page_queue);
  gpu_free(global_runtime_config.page_queue_head);
  gpu_free(global_runtime_config.page_queue_tail);
#if defined(MODE_ONLINE_PINNED)
  gpu_free(global_runtime_config.gpu_req_head);
  gpu_free(global_runtime_config.gpu_comp_tail);
  gpu_free(global_runtime_config.request_rids);
  gpu_free(global_runtime_config.free_rows);
  gpu_free(global_runtime_config.free_row_top);
  // pinned ring arrays (meta_tensors[11..22]) are Python-owned; do not free.
#endif
#endif
  int num_workers = global_runtime_config.num_workers;
  std::vector<TaskId *> host_worker_queues(num_workers * 2);
  cudaMemcpy(host_worker_queues.data(),
             global_runtime_config.worker_queues,
             (num_workers * 2) * sizeof(TaskId *),
             cudaMemcpyDeviceToHost);
  for (int i = 0; i < 2 * num_workers; i++) {
    gpu_free(host_worker_queues[i]);
  }
  gpu_free(global_runtime_config.worker_queues);
  int num_schedulers = global_runtime_config.num_local_schedulers +
                       global_runtime_config.num_remote_schedulers;
  std::vector<EventId *> host_sched_queues(num_schedulers + 1);
  cudaMemcpy(host_sched_queues.data(),
             global_runtime_config.sched_queues,
             (num_schedulers + 1) * sizeof(EventId *),
             cudaMemcpyDeviceToHost);
  for (int i = 0; i < num_schedulers + 1; i++) {
    gpu_free(host_sched_queues[i]);
  }
  gpu_free(global_runtime_config.sched_queues);
  gpu_free(global_runtime_config.first_tasks);
#ifdef USE_NVSHMEM
  nvshmem_barrier_all();
  nvshmem_finalize();
#endif
  // Free worker and scheduler streams
  cudaEventDestroy(global_runtime_config.prepare_done_event);
#ifdef MODE_OFFLINE
  cudaEventDestroy(global_runtime_config.worker_done_event);
  cudaEventDestroy(global_runtime_config.scheduler_done_event);
#endif
  cudaStreamDestroy(global_runtime_config.worker_stream);
  cudaStreamDestroy(global_runtime_config.scheduler_stream);
}

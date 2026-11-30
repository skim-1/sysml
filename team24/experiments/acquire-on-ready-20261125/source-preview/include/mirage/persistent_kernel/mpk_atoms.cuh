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
#pragma once
#ifndef MPK_DEFERRED_ACQUIRE_MODE
#define MPK_DEFERRED_ACQUIRE_MODE 0
#endif
#if MPK_DEFERRED_ACQUIRE_MODE<0 || MPK_DEFERRED_ACQUIRE_MODE>2
#error "Invalid deferred local acquire mode"
#endif

__device__ __forceinline__ int atom_add_release_gpu_s32(int *addr, int val) {
  int old_val;
  asm volatile("atom.add.release.gpu.s32 %0,[%1],%2;"
               : "=r"(old_val)
               : "l"(addr), "r"(val)
               : "memory");
  return old_val;
}

__device__ __forceinline__ unsigned long long int
    atom_add_release_gpu_u64(unsigned long long int *addr,
                             unsigned long long int val) {
  unsigned long long int old_val;
  asm volatile("atom.add.release.gpu.u64 %0,[%1],%2;"
               : "=l"(old_val)
               : "l"(addr), "l"(val)
               : "memory");
  return old_val;
}

__device__ __forceinline__ unsigned long long int
    atom_cas_release_gpu_u64(unsigned long long int *addr,
                             unsigned long long int cmp,
                             unsigned long long int val) {
  unsigned long long int old_val;
  asm volatile("atom.cas.release.gpu.b64 %0,[%1],%2,%3;"
               : "=l"(old_val)
               : "l"(addr), "l"(cmp), "l"(val)
               : "memory");
  return old_val;
}

__device__ __forceinline__ unsigned long long int
    ld_acquire_gpu_u64(unsigned long long int *addr) {
  unsigned long long int val;
  asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(val) : "l"(addr));
  return val;
}

__device__ __forceinline__ unsigned long long int
    ld_acquire_sys_u64(unsigned long long int *addr) {
  unsigned long long int val;
  asm volatile("ld.acquire.sys.u64 %0, [%1];"
               : "=l"(val)
               : "l"(addr)
               : "memory");
  return val;
}

__device__ __forceinline__ unsigned long long int
    ld_relaxed_gpu_u64(unsigned long long int *addr) {
  unsigned long long int val;
  asm volatile("ld.relaxed.gpu.u64 %0, [%1];" : "=l"(val) : "l"(addr));
  return val;
}

__device__ __forceinline__ void st_relaxed_gpu_u64(unsigned long long int *addr,
                                                   unsigned long long int val) {
  asm volatile("st.relaxed.gpu.u64 [%0], %1;" : : "l"(addr), "l"(val));
}

// System-scope acquire load (int32): safe to use for pinned CPU↔GPU rings.
__device__ __forceinline__ int32_t
    ld_acquire_sys_i32(volatile int32_t const *addr) {
  int32_t val;
  asm volatile("ld.acquire.sys.b32 %0, [%1];"
               : "=r"(val)
               : "l"(addr)
               : "memory");
  return val;
}

// System-scope release store (int32): ensures prior writes are visible to CPU
// before the handshake flag is updated.
__device__ __forceinline__ void st_release_sys_i32(int32_t volatile *addr,
                                                   int32_t val) {
  asm volatile("st.release.sys.b32 [%0], %1;"
               :
               : "l"(addr), "r"(val)
               : "memory");
}

#if defined(MPK_DYNAMIC_ROLES) || defined(MPK_QUEUE_PUBLISH_BATCH)
__device__ __forceinline__ void st_release_gpu_u64(unsigned long long *addr,
                                                  unsigned long long value) {
  asm volatile("st.release.gpu.u64 [%0], %1;" :: "l"(addr), "l"(value) : "memory");
}
#endif

// This path is used only after excluding NVSHMEM dependency events.
// Retain a compiler memory clobber as well as PTX acquire ordering.
__device__ __forceinline__ unsigned long long int
    ld_acquire_local_dependency_u64(unsigned long long int *addr) {
#ifdef MPK_GPU_LOCAL_POLL
  unsigned long long int val;
  asm volatile("ld.acquire.gpu.u64 %0, [%1];"
               : "=l"(val) : "l"(addr) : "memory");
  return val;
#else
  return ld_acquire_sys_u64(addr);
#endif
}

// A relaxed value is a hint only. A successful acquire is required to return.
__device__ __forceinline__ unsigned long long
ld_relaxed_sys_local_event_u64(unsigned long long *addr) {
  unsigned long long value;
  asm volatile("ld.relaxed.sys.u64 %0, [%1];"
               : "=l"(value) : "l"(addr) : "memory");
  return value;
}

template <bool SleepOnSuccess>
__device__ __forceinline__ void
wait_local_event_deferred_acquire_u64(unsigned long long *addr,
                                     unsigned long long needed) {
  // Ordinary polling originally skips the entire loop for a zero threshold.
  if (SleepOnSuccess && needed == 0) return;
  unsigned long long actual = ld_acquire_sys_u64(addr);
  if (SleepOnSuccess) __nanosleep(10);
  while (actual < needed) {
    if (!SleepOnSuccess) __nanosleep(10);
    while (ld_relaxed_sys_local_event_u64(addr) < needed) __nanosleep(10);
    // Recheck with acquire; do not authorize computation from the hint.
    actual = ld_acquire_sys_u64(addr);
    if (SleepOnSuccess) __nanosleep(10);
  }
}

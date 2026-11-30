#pragma once
#ifndef MPK_GLOBAL_EVENT_OPS_MASK
#define MPK_GLOBAL_EVENT_OPS_MASK 0
#endif
#if MPK_GLOBAL_EVENT_OPS_MASK<0 || MPK_GLOBAL_EVENT_OPS_MASK>3
#error "Invalid global event access mask"
#endif
#if MPK_GLOBAL_EVENT_OPS_MASK!=0
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM) || !defined(MPK_LOCAL_REDUCE_READY) || MPK_QUEUE_POLICY!=0 || !defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0
#error "Global event accesses require guarded offline zero-lending FIFO"
#endif
static int host_global_event_memory_type=0;
__device__ __forceinline__ unsigned long long
mpk_global_event_add_release_gpu(unsigned long long *p,unsigned long long value){
 unsigned long long old;
 size_t address=__cvta_generic_to_global(p);
 asm volatile("atom.global.release.gpu.add.u64 %0,[%1],%2;"
              : "=l"(old) : "l"(address),"l"(value) : "memory");
 return old;
}
__device__ __forceinline__ unsigned long long
mpk_global_event_load_acquire_sys(unsigned long long *p){
 unsigned long long value;
 size_t address=__cvta_generic_to_global(p);
 asm volatile("ld.acquire.sys.global.u64 %0,[%1];"
              : "=l"(value) : "l"(address) : "memory");
 return value;
}
#endif

#pragma once
#ifndef MPK_DEPENDENCY_BACKOFF_MODE
#define MPK_DEPENDENCY_BACKOFF_MODE 0
#endif
#if MPK_DEPENDENCY_BACKOFF_MODE<0 || MPK_DEPENDENCY_BACKOFF_MODE>4
#error "Invalid dependency backoff mode"
#endif
#ifdef __CUDACC__
#define MPK_BACKOFF_INLINE __host__ __device__ __forceinline__
#else
#define MPK_BACKOFF_INLINE inline
#endif
namespace mpk_backoff {
constexpr unsigned initial_delay = MPK_DEPENDENCY_BACKOFF_MODE==1 ? 0 : MPK_DEPENDENCY_BACKOFF_MODE==2 ? 50 : MPK_DEPENDENCY_BACKOFF_MODE==3 ? 200 : 10;
constexpr unsigned maximum_delay = MPK_DEPENDENCY_BACKOFF_MODE==4 ? 200 : initial_delay;
MPK_BACKOFF_INLINE unsigned next_delay(unsigned long long observed,
                                      unsigned long long &previous,
                                      unsigned &delay) {
#if MPK_DEPENDENCY_BACKOFF_MODE==4
  if(observed!=previous) {previous=observed;delay=initial_delay;}
  else {delay=delay>=100 ? maximum_delay : delay*2;}
  return delay;
#else
  return initial_delay;
#endif
}
}
#undef MPK_BACKOFF_INLINE

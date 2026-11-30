#pragma once
#include <cstddef>
#ifndef MPK_STATIC_STREAM_MODE
#define MPK_STATIC_STREAM_MODE 0
#endif
#if MPK_STATIC_STREAM_MODE<0 || MPK_STATIC_STREAM_MODE>2
#error "Invalid static worker stream mode"
#endif
#ifdef __CUDACC__
#define MPK_STREAM_INLINE __host__ __device__ __forceinline__
#else
#define MPK_STREAM_INLINE inline
#endif
namespace mpk_stream {
MPK_STREAM_INLINE std::size_t control_worker(std::size_t epoch, std::size_t tasks, std::size_t workers, std::size_t schedulers) {
  if(epoch==1) return 0;
  const std::size_t end_owner=(tasks-3)%workers;
  const std::size_t sid=end_owner/((workers+schedulers-1)/schedulers);
  const std::size_t q=workers/schedulers,rem=workers%schedulers;
  return sid<rem ? (q+1)*sid : q*sid+rem;
}
MPK_STREAM_INLINE std::size_t row_count(std::size_t tasks, std::size_t workers, std::size_t worker) {
  return tasks<=2+worker ? 0 : 1+(tasks-3-worker)/workers;
}
MPK_STREAM_INLINE std::size_t task_position(std::size_t workers, std::size_t worker, std::size_t row) {
  return 2+worker+row*workers;
}
MPK_STREAM_INLINE std::size_t batch_size(std::size_t rows, std::size_t next_row, std::size_t capacity) {
  return rows-next_row<capacity ? rows-next_row : capacity;
}
}
#undef MPK_STREAM_INLINE

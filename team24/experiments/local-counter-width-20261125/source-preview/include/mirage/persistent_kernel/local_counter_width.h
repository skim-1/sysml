#pragma once
#include <cstdint>
#ifndef MPK_LOCAL_COUNTER_BITS
#define MPK_LOCAL_COUNTER_BITS 64
#endif
#if MPK_LOCAL_COUNTER_BITS!=32 && MPK_LOCAL_COUNTER_BITS!=64
#error "Local event counter instructions must be32or64bits"
#endif
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__!=__ORDER_LITTLE_ENDIAN__
#error "Low-word counter prototype requires little-endian host export"
#endif
#ifdef __CUDACC__
#define MPK_LOCAL_COUNTER_INLINE __host__ __device__ __forceinline__
#else
#define MPK_LOCAL_COUNTER_INLINE inline
#endif
namespace mpk_local_counter {
#if MPK_LOCAL_COUNTER_BITS==32
using Word=unsigned int;
#else
using Word=unsigned long long;
#endif
constexpr unsigned bits=sizeof(Word)*8;
static_assert(bits==MPK_LOCAL_COUNTER_BITS,"Actual counter word width mismatch");
MPK_LOCAL_COUNTER_INLINE constexpr bool fits32(std::uint64_t triggers,std::uint64_t epochs) {
 return epochs!=0 && triggers<=0xffffffffull/epochs;
}
}
#undef MPK_LOCAL_COUNTER_INLINE

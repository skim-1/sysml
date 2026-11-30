#pragma once
#ifdef __CUDACC__
#define MPK_RING_HD __host__ __device__ __forceinline__
#else
#define MPK_RING_HD inline
#endif
namespace mpk_ring {
using U64=unsigned long long;
MPK_RING_HD bool power_of_two(U64 capacity) {return capacity && !(capacity & (capacity-1));}
template<bool Masked> MPK_RING_HD U64 index(U64 position,U64 capacity) {
 if constexpr(Masked)return position&(capacity-1);
 else return position%capacity;
}
}
#undef MPK_RING_HD

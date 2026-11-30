#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>
#ifndef MPK_COUNTER_LAYOUT
#define MPK_COUNTER_LAYOUT 0
#endif
#if MPK_COUNTER_LAYOUT<0 || MPK_COUNTER_LAYOUT>4
#error "Invalid event counter layout"
#endif
#ifdef __CUDACC__
#define MPK_COUNTER_INLINE __host__ __device__ __forceinline__
#else
#define MPK_COUNTER_INLINE inline
#endif
namespace mpk_counter {
using Counter=unsigned long long;
constexpr int mode=MPK_COUNTER_LAYOUT;
MPK_COUNTER_INLINE constexpr std::size_t index(std::size_t logical) {
#if MPK_COUNTER_LAYOUT==1
 return (logical&~std::size_t(255))|((logical&15)<<4)|((logical>>4)&15);
#elif MPK_COUNTER_LAYOUT==2
 return logical*4;
#elif MPK_COUNTER_LAYOUT==3
 return logical*16;
#else
 return logical;
#endif
}
MPK_COUNTER_INLINE constexpr std::size_t capacity(std::size_t logical_count) {
#if MPK_COUNTER_LAYOUT==1
 return (logical_count+255)&~std::size_t(255);
#elif MPK_COUNTER_LAYOUT==2
 return logical_count*4;
#elif MPK_COUNTER_LAYOUT==3 || MPK_COUNTER_LAYOUT==4
 return logical_count*16;
#else
 return logical_count;
#endif
}
struct View {
 Counter *data;
 MPK_COUNTER_INLINE Counter &operator[](std::size_t logical) const {return data[index(logical)];}
 MPK_COUNTER_INLINE operator Counter*() const {return data;}
 MPK_COUNTER_INLINE View &operator=(Counter *pointer) {data=pointer;return *this;}
};
static_assert(sizeof(Counter)==8,"Counter width must remain64bits");
static_assert(sizeof(View)==sizeof(Counter*) && alignof(View)==alignof(Counter*),"Counter view must preserve pointer layout");
static_assert(std::is_trivially_copyable<View>::value,"Counter view must support raw RuntimeConfig copy");
#if MPK_COUNTER_LAYOUT==0
using Storage=Counter*;
#else
using Storage=View;
#endif
MPK_COUNTER_INLINE Counter *raw(Storage const &storage) {
#if MPK_COUNTER_LAYOUT==0
 return storage;
#else
 return storage.data;
#endif
}
}
#undef MPK_COUNTER_INLINE

#pragma once
#ifdef __CUDACC__
#define MPK_DISPATCH_HD __host__ __device__
#else
#define MPK_DISPATCH_HD
#endif
namespace mpk_dispatch {
using U64 = unsigned long long;
MPK_DISPATCH_HD inline U64 count(U64 n, U64 workers, U64 first, U64 owned) {
  U64 rem = n % workers;
  U64 tail = rem > first ? rem - first : 0;
  return (n / workers) * owned + (tail < owned ? tail : owned);
}
MPK_DISPATCH_HD inline U64 position(U64 ordinal, U64 workers, U64 first, U64 owned) {
  return (ordinal / owned) * workers + first + ordinal % owned;
}
MPK_DISPATCH_HD inline U64 first_ordinal(U64 worker, U64 cursor, U64 owned) {
  return (worker + owned - cursor) % owned;
}
MPK_DISPATCH_HD inline U64 produced(U64 processed, U64 first, U64 owned) {
  return processed > first ? (processed - 1 - first) / owned + 1 : 0;
}
}
#undef MPK_DISPATCH_HD

#pragma once

// Experimental worker-local policies. FIFO compiles out the experimental path.
#ifndef MPK_QUEUE_POLICY
#define MPK_QUEUE_POLICY 0
#endif
#if MPK_QUEUE_POLICY < 0 || MPK_QUEUE_POLICY > 3
#error "MPK_QUEUE_POLICY must be 0 (fifo), 1 (ready), 2 (ready_priority), or 3 (published_bitmap)"
#endif

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#ifdef __CUDACC__
#define MPK_POLICY_HD __host__ __device__
#else
#define MPK_POLICY_HD
#endif

namespace mirage {
namespace queue_policy {

MPK_POLICY_HD inline int first_slot(uint32_t mask) {
  for (int i = 0; i < 32; ++i) {
    if (mask & (uint32_t(1) << i)) return i;
  }
  return -1;
}

// Never overtake a control task or cross an iteration boundary. Task IDs use
// the runtime's upper-32-bit iteration encoding. Ties retain queue order.
template <typename Id, typename Desc>
MPK_POLICY_HD uint32_t eligible_mask(uint32_t pending, Id const *ids,
                                    Desc const *descs, int size) {
  int first = first_slot(pending);
  if (first < 0) return 0;
  if (static_cast<int>(descs[first].task_type) < 100)
    return uint32_t(1) << first;
  uint32_t result = 0;
  auto iteration = ids[first] >> 32;
  for (int i = first; i < size; ++i) {
    if (ids[i] >> 32 != iteration ||
        static_cast<int>(descs[i].task_type) < 100) break;
    if (pending & (uint32_t(1) << i)) result |= uint32_t(1) << i;
  }
  return result;
}

MPK_POLICY_HD inline int choose_slot(uint32_t ready, int const *priorities) {
  int best = -1;
  for (int i = 0; i < 32; ++i) {
    if ((ready & (uint32_t(1) << i)) &&
        (best < 0 || priorities[i] > priorities[best])) best = i;
  }
  return best;
}

// Epoch-specific words avoid clearing a bit while another pass still uses it.
MPK_POLICY_HD inline uint64_t ready_bit(unsigned event) {
  return uint64_t(1) << (event & 63u);
}
MPK_POLICY_HD inline uint64_t ready_word_index(unsigned event, unsigned epoch,
                                              uint64_t words_per_epoch) {
  return uint64_t(epoch) * words_per_epoch + (event >> 6);
}

struct Dependency {
  int wait_event;
  int signal_event;
};

// Longest remaining LOCAL dependency chain, in tasks, not estimated time.
// Represent events as nodes to avoid expanding all producer/consumer pairs.
// Remote edges and graph-control edges are omitted by the caller.
inline std::vector<int> downstream_priorities(
    std::vector<Dependency> const &tasks, int num_events) {
  if (num_events < 0) throw std::invalid_argument("negative event count");
  int n = static_cast<int>(tasks.size());
  int total = n + num_events;
  std::vector<std::vector<int>> edges(total);
  std::vector<int> indegree(total, 0), order, rank(total, 0);
  auto add = [&](int from, int to) {
    edges[from].push_back(to);
    ++indegree[to];
  };
  for (int i = 0; i < n; ++i) {
    auto d = tasks[i];
    if (d.wait_event < -1 || d.wait_event >= num_events ||
        d.signal_event < -1 || d.signal_event >= num_events)
      throw std::invalid_argument("event index outside graph");
    if (d.wait_event >= 0) add(n + d.wait_event, i);
    if (d.signal_event >= 0) add(i, n + d.signal_event);
  }
  for (int i = 0; i < total; ++i)
    if (indegree[i] == 0) order.push_back(i);
  for (size_t k = 0; k < order.size(); ++k)
    for (int next : edges[order[k]])
      if (--indegree[next] == 0) order.push_back(next);
  if (static_cast<int>(order.size()) != total)
    throw std::invalid_argument("cycle in local task dependency graph");
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    int node = *it;
    int tail = 0;
    for (int next : edges[node]) tail = std::max(tail, rank[next]);
    rank[node] = tail + (node < n ? 1 : 0);
  }
  rank.resize(n);
  return rank;
}

} // namespace queue_policy
} // namespace mirage
#undef MPK_POLICY_HD

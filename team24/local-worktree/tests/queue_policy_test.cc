#include "mirage/persistent_kernel/queue_policy.h"
#include <cassert>
#include <iostream>
#include <random>

using namespace mirage::queue_policy;
struct Desc { int task_type; };

int main(int argc, char **) {
  if (argc > 1) {
    int n, events;
    std::cin >> n >> events;
    std::vector<Dependency> deps(n);
    for (auto &d : deps) std::cin >> d.wait_event >> d.signal_event;
    auto priorities = downstream_priorities(deps, events);
    for (int p : priorities) std::cout << p << '\n';
    return 0;
  }
  assert(ready_bit(0) == 1 && ready_bit(63) == (uint64_t(1) << 63));
  assert(ready_bit(64) == 1);
  assert(ready_word_index(63, 1, 3) == 3);
  assert(ready_word_index(64, 1, 3) == 4);
  assert(ready_word_index(64, 2, 3) == 7);
  // Distinct epochs never alias, including at 64-event word boundaries.
  uint64_t published[9] = {};
  for (unsigned epoch = 0; epoch < 3; ++epoch) {
    for (unsigned event = 0; event < 130; ++event) {
      int needed = 1 + event % 7;
      for (int count = 1; count <= needed; ++count) {
        auto word = ready_word_index(event, epoch, 3);
        if (count == needed) published[word] |= ready_bit(event);
        assert(bool(published[word] & ready_bit(event)) == (count == needed));
      }
    }
    if (epoch < 2) assert(published[(epoch+1)*3] == 0);
  }
  int priority[32] = {};
  priority[0] = 1; priority[1] = 5; priority[2] = 3;
  assert(choose_slot(0, priority) == -1);
  assert(choose_slot(7, priority) == 1);
  // A blocked high-priority task cannot win; ties retain queue order.
  assert(choose_slot(5, priority) == 2);
  priority[0] = 3;
  assert(choose_slot(5, priority) == 0);

  uint64_t ids[] = {1ull << 32, (1ull << 32) + 1,
                    (1ull << 32) + 2, 2ull << 32};
  Desc descs[] = {{101}, {120}, {10}, {101}};
  assert(eligible_mask(15, ids, descs, 4) == 3); // stop at BEGIN
  assert(eligible_mask(12, ids, descs, 4) == 4); // BEGIN runs alone
  descs[2].task_type = 120;
  assert(eligible_mask(15, ids, descs, 4) == 7); // stop at next iteration
  descs[1].task_type = 0;
  assert(eligible_mask(15, ids, descs, 4) == 1); // cannot pass termination
  assert(eligible_mask(14, ids, descs, 4) == 2);
  assert(eligible_mask(0, ids, descs, 4) == 0);

  // Fan-in/fan-out: A,B -> event0 -> C -> event1 -> D,E.
  auto rank = downstream_priorities({{-1,0}, {-1,0}, {0,1},
                                     {1,-1}, {1,-1}}, 2);
  assert((rank == std::vector<int>{3,3,2,1,1}));
  bool rejected = false;
  try { downstream_priorities({{0,0}}, 1); }
  catch (std::invalid_argument const &) { rejected = true; }
  assert(rejected);

  // Thousands of randomized, repeatedly refreshed bitmap selections. Check
  // blocked tasks never execute and every slot is retained until ready.
  std::mt19937 rng(24);
  for (int trial = 0; trial < 5000; ++trial) {
    int n = 1 + rng() % 16;
    uint32_t pending = (1u << n) - 1, cached = 0, executed = 0;
    int ready_at[16];
    for (int i = 0; i < n; ++i) {
      priority[i] = rng() % 20;
      ready_at[i] = rng() % 20;
    }
    for (int time = 0; pending; ++time) {
      assert(time < 100);
      for (int i = 0; i < n; ++i)
        if ((pending & (1u << i)) && time >= ready_at[i]) cached |= 1u << i;
      int slot = choose_slot(cached & pending, priority);
      if (slot < 0) continue;
      assert(time >= ready_at[slot]);
      assert(!(executed & (1u << slot)));
      for (int i = 0; i < n; ++i)
        if (cached & pending & (1u << i)) assert(priority[slot] >= priority[i]);
      executed |= 1u << slot;
      pending &= ~(1u << slot);
      cached &= pending;
    }
    assert(executed == (1u << n) - 1);
  }
  std::cout << "PASS: selection, fences, graph priorities, 5000 bitmap trials\n";
}

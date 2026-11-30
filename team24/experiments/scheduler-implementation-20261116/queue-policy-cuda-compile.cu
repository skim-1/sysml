#include <cuda_runtime.h>
#include "mirage/persistent_kernel/queue_policy.h"
struct Desc { int task_type; };
__global__ void policy_compile_check(unsigned long long *ids, Desc *descs,
                                     int *priorities, int *result) {
  auto mask = mirage::queue_policy::eligible_mask(7, ids, descs, 3);
  result[0] = mirage::queue_policy::choose_slot(mask, priorities);
}
std::vector<int> priority_compile_check() {
  return mirage::queue_policy::downstream_priorities({{-1,0},{0,-1}}, 1);
}

#include <cuda_runtime.h>
#include "global_event_ops.cuh"
struct Ptr { unsigned long long *value; };
__global__ void inspect_global_helpers(Ptr p,unsigned long long *result){
 result[0]=mpk_global_event_add_release_gpu(p.value,1);
 result[1]=mpk_global_event_load_acquire_sys(p.value);
}

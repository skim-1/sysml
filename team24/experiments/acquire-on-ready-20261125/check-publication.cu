// Concurrent publication test using the actual MPK device helpers.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "mirage/persistent_kernel/mpk_atoms.cuh"

#define CHECK(expr) do { cudaError_t e=(expr); if(e!=cudaSuccess) { \
  fprintf(stderr,"CUDA: %s line%d\n",cudaGetErrorString(e),__LINE__); return 1; } } while(0)
constexpr int Producers=100, Threads=128, Rounds=1000;

__global__ void publication(unsigned *payload,unsigned long long *counter,
                            unsigned long long *go,unsigned *errors,
                            int iteration,int mode) {
  if(blockIdx.x!=0) {
    if(threadIdx.x==0)
      while(ld_acquire_sys_u64(go)==0) __nanosleep(10);
    __syncthreads();
    if(blockIdx.x==Producers) __nanosleep(10000);
    unsigned i=(blockIdx.x-1)*Threads+threadIdx.x;
    payload[i]=(unsigned(iteration)*1315423911u)^i;
    __syncthreads();
    if(threadIdx.x==0) atom_add_release_gpu_u64(counter,1);
  } else {
    if(threadIdx.x==0) {
      atom_add_release_gpu_u64(go,1);
      if(mode==0) {
        unsigned long long actual=0;
        while(actual<Producers) {actual=ld_acquire_sys_u64(counter);__nanosleep(10);}
      } else if(mode==1) {
        wait_local_event_deferred_acquire_u64<true>(counter,Producers);
      } else if(mode==2) {
        while(ld_acquire_sys_u64(counter)<Producers) __nanosleep(10);
      } else {
        wait_local_event_deferred_acquire_u64<false>(counter,Producers);
      }
    }
    __syncthreads();
    for(unsigned i=threadIdx.x;i<Producers*Threads;i+=Threads)
      if(payload[i]!=((unsigned(iteration)*1315423911u)^i)) atomicAdd(errors,1u);
  }
}

int main(int argc,char **argv) {
  int gpu=argc>1 ? std::atoi(argv[1]) : 0;CHECK(cudaSetDevice(gpu));
  cudaDeviceProp prop;CHECK(cudaGetDeviceProperties(&prop,gpu));
  int blocks=0;CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,publication,Threads,0));
  if(blocks*prop.multiProcessorCount<Producers+1) {fprintf(stderr,"Insufficient concurrent residency\n");return 2;}
  unsigned *payload=nullptr,*errors=nullptr;unsigned long long *counter=nullptr,*go=nullptr;
  CHECK(cudaMalloc(&payload,Producers*Threads*sizeof(unsigned)));
  CHECK(cudaMalloc(&errors,sizeof(unsigned)));
  CHECK(cudaMalloc(&counter,sizeof(unsigned long long)));CHECK(cudaMalloc(&go,sizeof(unsigned long long)));
  for(int mode=0;mode<4;++mode) {
    for(int it=1;it<=Rounds;++it) {
      CHECK(cudaMemset(payload,0xff,Producers*Threads*sizeof(unsigned)));
      CHECK(cudaMemset(errors,0,sizeof(unsigned)));CHECK(cudaMemset(counter,0,sizeof(unsigned long long)));
      CHECK(cudaMemset(go,0,sizeof(unsigned long long)));
      publication<<<Producers+1,Threads>>>(payload,counter,go,errors,it,mode);
      CHECK(cudaGetLastError());unsigned wrong=0;unsigned long long done=0;
      CHECK(cudaMemcpy(&wrong,errors,sizeof(wrong),cudaMemcpyDeviceToHost));
      CHECK(cudaMemcpy(&done,counter,sizeof(done),cudaMemcpyDeviceToHost));
      if(wrong || done!=Producers) {fprintf(stderr,"FAIL gpu%d mode%d iteration%d wrong%u count%llu\n",gpu,mode,it,wrong,done);return 3;}
    }
    printf("PASS gpu%d mode%d rounds%d payload_checks%llu\n",gpu,mode,Rounds,
           static_cast<unsigned long long>(Rounds)*Producers*Threads);fflush(stdout);
  }
  CHECK(cudaFree(payload));CHECK(cudaFree(errors));CHECK(cudaFree(counter));CHECK(cudaFree(go));
  return 0;
}

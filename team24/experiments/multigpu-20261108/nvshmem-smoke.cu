#include <mpi.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#include <cstdio>
#include <cstdlib>
#define CUDA_OK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));MPI_Abort(MPI_COMM_WORLD,2);} }while(0)
__global__ void put_value(int *dst, int rank, int size) {
  if (threadIdx.x == 0) { nvshmem_int_p(dst,100+rank,(rank+1)%size); nvshmem_quiet(); }
}
int main(int argc,char**argv){
  MPI_Init(&argc,&argv); int rank,size; MPI_Comm comm=MPI_COMM_WORLD;
  MPI_Comm_rank(comm,&rank); MPI_Comm_size(comm,&size); CUDA_OK(cudaSetDevice(rank));
  nvshmemx_init_attr_t attr=NVSHMEMX_INIT_ATTR_INITIALIZER;attr.mpi_comm=&comm;
  int init=nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM,&attr);
  if(init){fprintf(stderr,"NVSHMEM init rank=%d code=%d\n",rank,init);MPI_Abort(comm,3);}
  int*dst=(int*)nvshmem_malloc(sizeof(int));CUDA_OK(cudaMemset(dst,0,sizeof(int)));
  nvshmem_barrier_all();void*args[]={&dst,&rank,&size};
  int launch=nvshmemx_collective_launch((void*)put_value,dim3(1),dim3(32),args,0,0);
  if(launch)MPI_Abort(comm,4);CUDA_OK(cudaDeviceSynchronize());nvshmem_barrier_all();
  int got=-1;CUDA_OK(cudaMemcpy(&got,dst,sizeof(int),cudaMemcpyDeviceToHost));
  printf("NVSHMEM_SMOKE rank=%d size=%d got=%d expected=%d\n",rank,size,got,100+(rank+size-1)%size);fflush(stdout);
  if(got!=100+(rank+size-1)%size)MPI_Abort(comm,5);
  nvshmem_free(dst);nvshmem_finalize();MPI_Finalize();return 0;
}

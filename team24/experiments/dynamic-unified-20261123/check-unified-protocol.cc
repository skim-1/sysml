// Exercise the actual new scheduler-phase code with CPU atomic/barrier mocks.
// This verifies checkpoint/restore and termination, not CUDA memory ordering.
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
using U = unsigned long long;
constexpr int SCHEDULERS_PER_BLOCK=4, MAX_WORKER_PER_SCHEDULER=4;
constexpr int EVENT_LAUNCH_DEPENDENT_TASKS=903;
struct ThreadIndex { int x; }; thread_local ThreadIndex threadIdx;
class Barrier {
  std::mutex m; std::condition_variable cv; int count=0, generation=0, n;
public:
  explicit Barrier(int size):n(size){}
  void wait(){std::unique_lock<std::mutex> lock(m);int g=generation;
    if(++count==n){count=0;++generation;cv.notify_all();}
    else cv.wait(lock,[&]{return generation!=g;});}
};
thread_local Barrier *cta;
#define __device__
#define __forceinline__ inline
#define __syncthreads() cta->wait()
#define __nanosleep(x) std::this_thread::yield()
#define SM_S_START(x) ((void)0)
#define SM_S_END(x) ((void)0)
using EventId=U;
struct EventDesc{int event_type;U first_task_id,last_task_id;};
struct RuntimeConfig {
  int num_workers,num_local_schedulers;
  U dynamic_epochs,per_worker_queue_len,per_sched_queue_len;
  U **worker_queues,**sched_queues,*worker_queue_last_ready_task_id,*sched_queue_last_ready_event_id,*dynamic_epoch_ends;
  EventDesc *all_events;
};
inline void get_first_last_ids(U n,U s,U sid,U *first,U *last){
  U q=n/s,r=n%s;*first=sid<r?(q+1)*sid:q*sid+r;*last=*first+q+(sid<r);
}
inline U ld_acquire_gpu_u64(U *p){return __atomic_load_n(p,__ATOMIC_ACQUIRE);}
inline U ld_relaxed_gpu_u64(U *p){return __atomic_load_n(p,__ATOMIC_RELAXED);}
inline void st_relaxed_gpu_u64(U *p,U v){__atomic_store_n(p,v,__ATOMIC_RELAXED);}
inline void st_release_gpu_u64(U *p,U v){__atomic_store_n(p,v,__ATOMIC_RELEASE);}
inline U atom_add_release_gpu_u64(U *p,U v){return __atomic_fetch_add(p,v,__ATOMIC_RELEASE);}
inline U compute_task_id(U epoch,U task){return (epoch<<32)|task;}
inline bool is_termination_event(EventId id,EventDesc e){return id==2;}
#include "unified_lending.cuh"

int main(){
  constexpr int W=104,S=32,E=17,N=414,CAP=2048;
  std::vector<std::vector<U>> wq(W,std::vector<U>(CAP));
  std::vector<std::vector<U>> sq(S+1,std::vector<U>(E+1,1));
  for(int i=0;i<S;++i)sq[i][0]=2;
  std::vector<U*> wp(W),sp(S+1);
  for(int i=0;i<W;++i)wp[i]=wq[i].data();for(int i=0;i<=S;++i)sp[i]=sq[i].data();
  std::vector<U> wt(W),st(S+1),ends((E+1)*W);st[S]=E;
  EventDesc events[3]={{0,0,0},{903,2,N},{0,0,0}};
  RuntimeConfig config{W,S,E+1,CAP,E+1,wp.data(),sp.data(),wt.data(),st.data(),ends.data(),events};
  std::vector<std::vector<U>> expected(W);
  std::vector<std::vector<U>> counts(E+1,std::vector<U>(W));
  std::vector<U> rotor(S);
  for(int sid=16;sid<S;++sid){U first,last;get_first_last_ids(W,S,sid,&first,&last);rotor[sid]=first;}
  for(int epoch=1;epoch<=E;++epoch){
    for(int sid=16;sid<S;++sid){U first,last;get_first_last_ids(W,S,sid,&first,&last);
      for(int base=2;base<N;base+=W)for(U j=first;j<last;++j){
        U task=base+j;if(task>=N)continue;U w=rotor[sid];expected[w].push_back(compute_task_id(epoch,task));
        rotor[sid]=w==last-1?first:w+1;}
    }
    for(int w=0;w<W;++w)counts[epoch][w]=expected[w].size();
  }
  UnifiedLendingShared state[4]{};Barrier b0(4),b1(4),b2(4),b3(4),all(16);
  Barrier *barriers[4]={&b0,&b1,&b2,&b3};std::vector<std::thread> threads;
  for(int block=0;block<4;++block)for(int warp=0;warp<4;++warp)threads.emplace_back([&,block,warp]{
    cta=barriers[block];threadIdx.x=warp*32;
    init_unified_lending(config,block+4,state[block]);all.wait();
    for(int epoch=1;epoch<=E;++epoch){
      bool ok=dispatch_unified_lending_epoch(config,block+4,100+block,state[block]);assert(ok);
      assert(state[block].end_position==counts[epoch][100+block]);
      all.wait();
      if(block==0 && warp==0){
        for(int w=56;w<W;++w){assert(wt[w]==counts[epoch][w]);
          assert(ends[epoch*W+w]==counts[epoch][w]);
          for(U i=0;i<wt[w];++i)assert(wq[w][i]==expected[w][i]);}
        for(int b=0;b<4;++b)for(int q=0;q<4;++q){
          assert(state[b].cursor[q][0]==0 && state[b].cursor[q][1]==static_cast<U>(epoch));
          assert(state[b].iteration[q]==static_cast<U>(epoch));}
        if(epoch==E)for(int sid=16;sid<S;++sid)st_release_gpu_u64(&st[sid],1);
      }
      all.wait();
    }
    bool ok=dispatch_unified_lending_epoch(config,block+4,100+block,state[block]);assert(!ok);
  });
  for(auto &t:threads)t.join();
  for(int w=56;w<W;++w){assert(wt[w]==counts[E][w]+1);assert(wq[w][wt[w]-1]==0);}
  std::cout<<"PASS: actual phase helper, 16 scheduler lanes, 17 checkpoint/restore passes, partial partitions, exact queues and termination\n";
}

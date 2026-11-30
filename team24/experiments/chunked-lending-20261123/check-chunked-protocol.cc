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
  U *dynamic_chunk_ends;
  unsigned dynamic_chunks_per_epoch;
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
#include "chunked_lending.cuh"

int main(int argc,char **argv){
  const int W=104,S=32,E=argc>1?std::stoi(argv[1]):17,N=argc>2?std::stoi(argv[2]):29948,CAP=8192;
  const int total_rows=(N-2+W-1)/W,P=(total_rows+MPK_LEND_CHUNK_ROWS-1)/MPK_LEND_CHUNK_ROWS;
  std::vector<std::vector<U>> wq(W,std::vector<U>(CAP));
  std::vector<std::vector<U>> sq(S+1,std::vector<U>(E+1,1));
  for(int i=0;i<S;++i)sq[i][0]=2;
  std::vector<U*> wp(W),sp(S+1);
  for(int i=0;i<W;++i)wp[i]=wq[i].data();for(int i=0;i<=S;++i)sp[i]=sq[i].data();
  std::vector<U> wt(W),st(S+1),ends((E+1)*W),chunkends((E+1)*P*W);st[S]=E;
  EventDesc events[3]={{0,0,0},{903,2,static_cast<U>(N)},{0,0,0}};
  RuntimeConfig config{W,S,static_cast<U>(E+1),CAP,static_cast<U>(E+1),wp.data(),sp.data(),wt.data(),st.data(),ends.data(),events,chunkends.data(),static_cast<unsigned>(P)};
  std::vector<std::vector<U>> expected(W);
  std::vector<std::vector<U>> counts(E*P,std::vector<U>(W));
  std::vector<U> rotor(S);
  for(int sid=16;sid<S;++sid){U first,last;get_first_last_ids(W,S,sid,&first,&last);rotor[sid]=first;}
  // Independent serial task distribution, checkpointed at global row frontiers.
  for(int epoch=1;epoch<=E;++epoch){
    for(int chunk=0;chunk<P;++chunk){
      const int rowend=std::min(total_rows,(chunk+1)*MPK_LEND_CHUNK_ROWS);
      for(int sid=16;sid<S;++sid){U first,last;get_first_last_ids(W,S,sid,&first,&last);
        for(int row=chunk*MPK_LEND_CHUNK_ROWS;row<rowend;++row)for(U j=first;j<last;++j){
          U task=2+row*W+j;if(task>=static_cast<U>(N))continue;U w=rotor[sid];expected[w].push_back(compute_task_id(epoch,task));
          rotor[sid]=w==last-1?first:w+1;}
      }
      for(int w=0;w<W;++w)counts[(epoch-1)*P+chunk][w]=expected[w].size();
    }
  }
  UnifiedLendingShared state[4]{};Barrier b0(4),b1(4),b2(4),b3(4),all(16);
  Barrier *barriers[4]={&b0,&b1,&b2,&b3};std::vector<std::thread> threads;
  for(int block=0;block<4;++block)for(int warp=0;warp<4;++warp)threads.emplace_back([&,block,warp]{
    cta=barriers[block];threadIdx.x=warp*32;
    init_unified_lending(config,block+4,state[block]);all.wait();
    for(int epoch=1;epoch<=E;++epoch)for(int chunk=0;chunk<P;++chunk){
      if((block+epoch+chunk)%3==0)std::this_thread::yield();
      bool ok=dispatch_unified_lending_epoch(config,block+4,100+block,state[block]);assert(ok);
      U end=counts[(epoch-1)*P+chunk][100+block];
      assert(state[block].end_position==end);
      assert(state[block].current_epoch==static_cast<U>(epoch));
      assert(state[block].current_chunk==static_cast<U>(chunk));
      for(U i=0;i<end;++i)assert(wq[100+block][i]==expected[100+block][i]);
      assert(state[block].cursor[warp][0]==0 && state[block].cursor[warp][1]==static_cast<U>(epoch));
      assert(state[block].iteration[warp]==static_cast<U>(epoch));
      cta->wait(); // fake worker/role return; no cross-CTA phase barrier
    }
    all.wait();
    if(block==0 && warp==0)for(int sid=16;sid<S;++sid)st_release_gpu_u64(&st[sid],1);
    all.wait();
    bool ok=dispatch_unified_lending_epoch(config,block+4,100+block,state[block]);assert(!ok);
  });
  for(auto &t:threads)t.join();
  U lo,last;get_first_last_ids(W,S,16,&lo,&last);
  for(int w=static_cast<int>(lo);w<W;++w){
    assert(wt[w]==expected[w].size()+1);assert(wq[w][wt[w]-1]==0);
    for(U i=0;i<expected[w].size();++i)assert(wq[w][i]==expected[w][i]);
    assert(ends[E*W+w]==expected[w].size());
    for(int epoch=1;epoch<=E;++epoch)for(int chunk=0;chunk<P;++chunk)
      assert(chunkends[(epoch*P+chunk)*W+w]==counts[(epoch-1)*P+chunk][w]+1);
  }
  std::cout<<"PASS rows="<<MPK_LEND_CHUNK_ROWS<<" epochs="<<E<<" chunks/epoch="<<P<<" tasks="<<N<<" asynchronous CTA phases, exact queues/cursors, empty-prefix encoding and termination\n";
}

#include "static_worker_stream.h"
#include <cassert>
#include <vector>
#include <cstddef>
int main(){
 for(std::size_t workers=1;workers<=100;++workers) for(std::size_t tasks=2;tasks<500;++tasks){
  std::vector<int> seen(tasks,0);
  for(std::size_t w=0;w<workers;++w){
   auto rows=mpk_stream::row_count(tasks,workers,w);std::size_t row=0;
   while(row<rows){auto count=mpk_stream::batch_size(rows,row,16);assert(count>0&&count<=16);
    for(std::size_t j=0;j<count;++j){auto t=mpk_stream::task_position(workers,w,row+j);assert(t>=2&&t<tasks);++seen[t];}row+=count;
   }
  }
  for(std::size_t t=2;t<tasks;++t)assert(seen[t]==1);
 }
 // Check the actual audited plan across119epochs and every worker.
 assert(mpk_stream::control_worker(1,29948,100,32)==0);
 for(std::size_t e=2;e<=120;++e)assert(mpk_stream::control_worker(e,29948,100,32)==37);
 std::size_t checked=0;
 for(std::size_t e=1;e<=119;++e)for(std::size_t w=0;w<100;++w){
  auto rows=mpk_stream::row_count(29948,100,w);
  assert(rows==(w<46?300:299));
  for(std::size_t r=0;r<rows;++r){assert(mpk_stream::task_position(100,w,r)==2+w+r*100);++checked;}
 }
 assert(checked==3563574);
}

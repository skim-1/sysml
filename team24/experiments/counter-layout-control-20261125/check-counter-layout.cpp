#include "counter_layout.h"
#include <cassert>
#include <vector>
#include <cstring>
#include <cstddef>
using namespace mpk_counter;
struct Original {int prefix;Counter *counter;void *suffix;};
struct Mapped {int prefix;Storage counter;void *suffix;};
static_assert(sizeof(Original)==sizeof(Mapped));
static_assert(alignof(Original)==alignof(Mapped));
static_assert(offsetof(Original,counter)==offsetof(Mapped,counter));
static_assert(offsetof(Original,suffix)==offsetof(Mapped,suffix));
static_assert(std::is_same<Storage,Counter*>::value==(mode==0));
void *accept_raw_pointer(void *pointer){return pointer;}
int main(){
 std::vector<std::size_t> sizes;for(std::size_t n=0;n<1025;++n)sizes.push_back(n);sizes.push_back(11338);sizes.push_back(65537);
 for(auto n:sizes){
  std::vector<Counter> physical(capacity(n),0);std::vector<bool> used(capacity(n),false);Storage storage;storage=physical.data();
  assert(raw(storage)==physical.data());assert(accept_raw_pointer(storage)==physical.data());
  for(std::size_t i=0;i<n;++i){auto address=index(i);assert(address<capacity(n));assert(!used[address]);used[address]=true;storage[i]=13*i+7;}
  for(int i=0;i<static_cast<int>(n);++i)storage[i]=17*static_cast<Counter>(i)+9;
  for(std::size_t i=0;i<n;++i)assert(physical[index(i)]==17*i+9);
  for(std::size_t i=0;i<n;++i)storage[i]=13*i+7;
  Storage copied;std::memcpy(&copied,&storage,sizeof(Storage));
  for(std::size_t i=0;i<n;++i){assert(copied[i]==13*i+7);assert(physical[index(i)]==13*i+7);}
  if(mode==0)assert(capacity(n)==n);
  if(mode==2)assert(capacity(n)==4*n);
  if(mode==3 || mode==4)assert(capacity(n)==16*n);
  if(mode==4)for(std::size_t i=0;i<n;++i)assert(index(i)==i);
  if((mode==2 || mode==3) && n>1)for(std::size_t i=1;i<n;++i)assert((index(i)-index(i-1))*sizeof(Counter)>=32);
 }
}

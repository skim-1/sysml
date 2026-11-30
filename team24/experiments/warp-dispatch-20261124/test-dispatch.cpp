#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>
#include <vector>
#include "cooperative_dispatch_math.h"
using U=unsigned long long;
int main(){
 std::mt19937 rng(240031);U scenarios=0,entries=0;
 for(U workers:{96u,100u,104u,108u,112u,128u}) for(U schedulers:{32u})
 for(U sid=0;sid<schedulers;++sid){
  U q=workers/schedulers,r=workers%schedulers;
  U first=sid<r?(q+1)*sid:q*sid+r,owned=q+(sid<r);
  for(U chunk:{32u,128u}) for(int writers:{1,32}) for(U cursor=0;cursor<owned;++cursor)
  for(int trial=0;trial<14;++trial){
   U n=trial==0?29946:trial==1?0:rng()%1400;
   std::vector<std::vector<U>> ref(owned);
   U current=cursor;
   for(U row=0;row<(n+workers-1)/workers;++row)for(U j=first;j<first+owned;++j){
    U pos=row*workers+j;if(pos>=n)continue;
    ref[current].push_back(pos);current=(current+1)%owned;
   }
   U count=mpk_dispatch::count(n,workers,first,owned);
   U expected=0;for(auto const &v:ref)expected+=v.size();assert(count==expected);
   const U capacity=127,empty=~U(0);
   std::vector<std::vector<U>> ring(owned,std::vector<U>(capacity,empty));
   std::vector<U> bases(owned),consumed(owned);
   for(auto &b:bases)b=rng()%10000;
   for(U start=0;start<count;start+=chunk){
    U end=std::min(start+chunk,count);
    for(int lane=0;lane<writers;++lane) for(U ordinal=start+lane;ordinal<end;ordinal+=writers){
     U w=(ordinal+cursor)%owned,firstord=mpk_dispatch::first_ordinal(w,cursor,owned);
     U offset=(ordinal-firstord)/owned,slot=(bases[w]+offset)%capacity;
     assert(ring[w][slot]==empty);
     ring[w][slot]=mpk_dispatch::position(ordinal,workers,first,owned);++entries;
    }
    for(U w=0;w<owned;++w){
     U tail=mpk_dispatch::produced(end,mpk_dispatch::first_ordinal(w,cursor,owned),owned);
     assert(tail<=ref[w].size() && tail>=consumed[w]);
     for(U k=consumed[w];k<tail;++k){U slot=(bases[w]+k)%capacity;assert(ring[w][slot]==ref[w][k]);ring[w][slot]=empty;}
     consumed[w]=tail;
    }
   }
   for(U w=0;w<owned;++w)assert(consumed[w]==ref[w].size());
   assert((cursor+count)%owned==current);++scenarios;
  }
 }
 std::cout<<"{\"scenarios\":"<<scenarios<<",\"queue_entries_checked\":"<<entries<<",\"pass\":true}\n";
}

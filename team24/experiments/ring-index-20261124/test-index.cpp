#include <cassert>
#include <iostream>
#include <random>
#include "queue_ring_index.h"
int main(){
 std::mt19937_64 rng(240032);unsigned long long cases=0;
 for(unsigned long long capacity:{1ull,2ull,4096ull,8192ull,65536ull}){
  assert(mpk_ring::power_of_two(capacity));
  for(unsigned long long pos:{0ull,1ull,capacity-1,capacity,capacity+1,~0ull,~0ull-1}){
   assert(mpk_ring::index<true>(pos,capacity)==mpk_ring::index<false>(pos,capacity));++cases;
  }
  for(int i=0;i<250000;++i){auto pos=rng();assert(mpk_ring::index<true>(pos,capacity)==mpk_ring::index<false>(pos,capacity));++cases;}
 }
 for(unsigned long long bad:{0ull,3ull,4095ull,8191ull})assert(!mpk_ring::power_of_two(bad));
 std::cout<<"{\"index_cases\":"<<cases<<",\"pass\":true}\n";
}

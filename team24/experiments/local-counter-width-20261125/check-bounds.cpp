#include "local_counter_width.h"
#include <cassert>
#include <cstdint>
#include <cstring>
int main(){
 using mpk_local_counter::fits32;
 assert(fits32(100,119));assert(fits32(0xffffffffull,1));assert(!fits32(0xffffffffull,2));assert(!fits32(1,0));assert(!fits32(1,0xffffffffffffffffull));
 assert(fits32(0xffffffffull/119,119));assert(!fits32(0xffffffffull/119+1,119));
 for(std::uint64_t n=0;n<=1000;++n)for(std::uint64_t e=0;e<=257;++e)assert(fits32(n,e)==(e>0 && n*e<=0xffffffffull));
 // Physical64-bit slot,zero upperhalf,logical value is unchanged after bounded
 //32-bit updates. Device acquire/release semantics still need actualGPUtests.
 std::uint64_t slot=0;
 for(std::uint32_t n=1;n<=11900;++n){std::memcpy(&slot,&n,sizeof(n));assert(slot==n);}
 assert(mpk_local_counter::bits==MPK_LOCAL_COUNTER_BITS);
}

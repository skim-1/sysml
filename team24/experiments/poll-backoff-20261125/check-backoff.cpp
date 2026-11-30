#include <cassert>
#include "poll_backoff.h"
int main() {
 unsigned long long previous=~0ull;unsigned delay=mpk_backoff::initial_delay;
#if MPK_DEPENDENCY_BACKOFF_MODE==4
 unsigned expected[]={10,20,40,80,160,200,200,200};
 for(unsigned e:expected)assert(mpk_backoff::next_delay(0,previous,delay)==e);
 assert(mpk_backoff::next_delay(1,previous,delay)==10);
 assert(mpk_backoff::next_delay(1,previous,delay)==20);
 assert(mpk_backoff::next_delay(2,previous,delay)==10);
 for(unsigned i=0;i<10000;i++)assert(mpk_backoff::next_delay(2,previous,delay)<=200);
#else
 for(unsigned long long count=0;count<100;count++)assert(mpk_backoff::next_delay(count,previous,delay)==mpk_backoff::initial_delay);
#endif
}

#include <iostream>
#include "single_store_proof.h"
struct Task{unsigned long long dependent_event,trigger_event;};
struct Event{int event_type,num_triggers;};
int main(){size_t n,m;int rank;std::cin>>n>>m>>rank;std::vector<Task> tasks(n);std::vector<Event> events(m);std::vector<unsigned long long> aux(n);
 for(auto &e:events)std::cin>>e.event_type>>e.num_triggers;
 for(size_t i=0;i<n;++i)std::cin>>tasks[i].dependent_event>>tasks[i].trigger_event>>aux[i];
 if(!std::cin)return 2;auto count=mpk_single_store::validate(tasks,events,aux,rank);std::cout<<count<<"\n";}

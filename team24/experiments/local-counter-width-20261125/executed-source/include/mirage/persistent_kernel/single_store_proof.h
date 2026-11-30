#pragma once
#include <vector>
#include <stdexcept>
#include <limits>
namespace mpk_single_store {
using U64=unsigned long long;
template<typename Task,typename Event,typename EventId>
size_t validate(std::vector<Task> const &tasks,std::vector<Event> const &events,
                std::vector<EventId> const &local_dependencies,int rank){
 if(events.size()<3 || events.size()>static_cast<size_t>(std::numeric_limits<int>::max()) ||
    local_dependencies.size()!=tasks.size() || events[0].event_type!=911 ||
    events[1].event_type!=903 || events.back().event_type!=910)
  throw std::invalid_argument("Unsupported single-store graph controls");
 for(size_t e=2;e+1<events.size();++e)
  if(events[e].event_type!=900)throw std::invalid_argument("Unsupported single-store event type");
 auto local=[&](U64 event)->int{
  if(event==0x7ffffffffffffffeULL || (event&0x1e00000000000000ULL) ||
     ((event>>32)&0xffff)!=static_cast<U64>(rank))return -1;
  size_t e=event&0xffffffffULL;
  if(e>=events.size())throw std::invalid_argument("Single-store event outside graph");
  return static_cast<int>(e);
 };
 std::vector<std::vector<size_t>> producers(events.size()),parents(tasks.size());
 std::vector<unsigned char> remote_observed(events.size(),0);
 for(auto const &task:tasks){U64 e=task.dependent_event;if(e!=0x7ffffffffffffffeULL && (e&0x1e00000000000000ULL) && ((e>>32)&0xffff)==static_cast<U64>(rank)){size_t i=e&0xffffffffULL;if(i>=events.size())throw std::invalid_argument("Remote dependency outside graph");remote_observed[i]=1;}}
 for(size_t t=1;t<tasks.size();++t){int e=local(tasks[t].trigger_event);if(e>=0)producers[e].push_back(t);}
 std::vector<size_t> roots;
 for(size_t e=0;e<events.size();++e)if(events[e].event_type==910)
  roots.insert(roots.end(),producers[e].begin(),producers[e].end());
 if(roots.size()!=1)throw std::invalid_argument("Single-store requires one pass-end task");
 for(size_t t=1;t<tasks.size();++t){
  int deps[2]={local(tasks[t].dependent_event),local(local_dependencies[t])};
  for(int e:deps)if(e>=0){
   if(e==0 || static_cast<size_t>(e)==events.size()-1)throw std::invalid_argument("Cross-pass dependency is unsupported");
   if(e==1)continue; // BEGIN is a boundary, never a same-pass predecessor chain.
   for(size_t parent:producers[e]){
    if(parent>=t)throw std::invalid_argument("Single-store graph is not topological");
    parents[t].push_back(parent);
   }
  }
 }
 std::vector<unsigned char> reached(tasks.size(),0);auto pending=roots;
 while(!pending.empty()){
  size_t t=pending.back();pending.pop_back();if(reached[t])continue;reached[t]=1;
  pending.insert(pending.end(),parents[t].begin(),parents[t].end());
 }
 size_t safe=0;
 for(size_t e=2;e+1<events.size();++e){
  if(events[e].num_triggers!=1 || producers[e].empty())continue;
  if(remote_observed[e] || producers[e].size()!=1 || !reached[producers[e][0]])
   throw std::invalid_argument("Single producer is not ordered before local pass end");
  ++safe;
 }
 return safe;
}
}

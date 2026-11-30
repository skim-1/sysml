#include <cassert>
#include <iostream>
#include "single_store_proof.h"
using U=unsigned long long;
constexpr U invalid=0x7ffffffffffffffeULL;
struct Task{U dependent_event,trigger_event;};
struct Event{int event_type,num_triggers;};
int main(){
 std::vector<Event> events={{911,1},{903,1},{900,1},{900,1},{910,1}};
 std::vector<Task> tasks={{invalid,invalid},{invalid,1},{1,2},{2,3},{3,4}};
 std::vector<U> aux(tasks.size(),invalid);
 assert(mpk_single_store::validate(tasks,events,aux,0)==2);
 // A producer outside the pass-end ancestry is rejected.
 auto broken=tasks;broken[4].dependent_event=2;
 bool caught=false;try{mpk_single_store::validate(broken,events,aux,0);}catch(std::invalid_argument const&){caught=true;}assert(caught);
 // The already checked local-reduction edge can establish the missing order.
 aux[4]=3;assert(mpk_single_store::validate(broken,events,aux,0)==2);aux[4]=invalid;
 // Two local producers cannot claim a single-producer counter.
 broken=tasks;broken.push_back({1,2});auto aux2=aux;aux2.push_back(invalid);
 caught=false;try{mpk_single_store::validate(broken,events,aux2,0);}catch(std::invalid_argument const&){caught=true;}assert(caught);
 events[2].event_type=901;caught=false;try{mpk_single_store::validate(tasks,events,aux,0);}catch(std::invalid_argument const&){caught=true;}assert(caught);
 std::cout<<"{\"safe_graph_auxiliary_edge_unsafe_ancestry_duplicate_and_scope_checks\":true}\n";
}

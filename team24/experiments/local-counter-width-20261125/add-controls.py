from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 t=p.with_name(p.name+'.localword-tmp');t.write_text(s);os.replace(t,p)
p=root/'include/mirage/persistent_kernel/mpk_atoms.cuh';s=p.read_text();s=one(s,'#pragma once','#pragma once\n#include "local_counter_width.h"');s+='''
// Local EVENT counters only. Queue cursors and NVSHMEM counters retain64bits.
__device__ __forceinline__ unsigned long long
ld_acquire_local_event_u64(unsigned long long *addr) {
#if MPK_LOCAL_COUNTER_BITS==32
  unsigned int value;
  asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(value) : "l"(addr) : "memory");
  return static_cast<unsigned long long>(value);
#else
  return ld_acquire_local_dependency_u64(addr);
#endif
}
__device__ __forceinline__ unsigned long long
ld_acquire_local_guard_event_u64(unsigned long long *addr) {
#if MPK_LOCAL_COUNTER_BITS==32
  return ld_acquire_local_event_u64(addr);
#else
  return ld_acquire_sys_u64(addr);
#endif
}
__device__ __forceinline__ unsigned long long
atom_add_release_local_event_u64(unsigned long long *addr,unsigned long long increment) {
#if MPK_LOCAL_COUNTER_BITS==32
  unsigned int old;
  asm volatile("atom.add.release.gpu.u32 %0,[%1],%2;" : "=r"(old) : "l"(addr),"r"(static_cast<unsigned int>(increment)) : "memory");
  return static_cast<unsigned long long>(old);
#else
  return atom_add_release_gpu_u64(addr,increment);
#endif
}
''';save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text();s=one(s,'#include "queue_ring_index.h"','''#include "queue_ring_index.h"
#if MPK_LOCAL_COUNTER_BITS==32
#if !defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0 || !defined(MPK_EXPLICIT_WORKER_STATE) || !defined(MPK_DYNAMIC_ROLES) || MPK_QUEUE_POLICY!=0 || !defined(MPK_LOCAL_REDUCE_READY) || defined(MPK_FAST_EMPTY_SIGNALS) || defined(MPK_SINGLE_PRODUCER_STORE) || defined(MPK_GPU_LOCAL_POLL)
#error "32-bit local events require original guarded zero-lending FIFO"
#endif
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM)
#error "32-bit local events require offline NVSHMEM"
#endif
#endif''')
s=one(s,'while (ld_acquire_sys_u64(&config.all_event_counters[local_index]) < needed)','while (ld_acquire_local_guard_event_u64(&config.all_event_counters[local_index]) < needed)')
s=one(s,'ld_acquire_local_dependency_u64(&config.all_event_counters[event_index]);','ld_acquire_local_event_u64(&config.all_event_counters[event_index]);')
s=one(s,'EventCounter count = atom_add_release_gpu_u64(\n            &config.all_event_counters[event_index], 1);','EventCounter count = atom_add_release_local_event_u64(\n            &config.all_event_counters[event_index], 1);')
s=one(s,'          // Launch task 1 (begin_task_graph) for the next iteration','''#if MPK_LOCAL_COUNTER_BITS==32
          // Enforce the host-proven counter bound at graph admission,not per tile.
          if(iteration_num+1>=config.dynamic_epochs) __trap();
#endif
          // Launch task 1 (begin_task_graph) for the next iteration''')
s=one(s,'static RuntimeConfig global_runtime_config;','''static RuntimeConfig global_runtime_config;
static unsigned long long host_local_counter_events=0;
static unsigned long long host_local_counter_epochs=0;
static unsigned long long host_local_counter_count_bound=0;
#if MPK_LOCAL_COUNTER_BITS==32
// All ranks validate their ACTUAL graph. No width mixing at a physical event.
static void validate_local_counter_width(std::vector<FullTaskDesc> const &tasks,
    std::vector<EventDesc> const &events,std::vector<EventId> const &guards,
    int rank,int ranks,int workers,int schedulers,int remote_schedulers,
    int requests,int max_sequence) {
  int bad=(ranks!=4 || workers!=100 || schedulers!=32 || remote_schedulers!=0 || requests!=1 || max_sequence!=118 || tasks.size()!=29948 || events.size()!=11338);
  int any_bad=0;
  MPI_Allreduce(&bad,&any_bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
  if(any_bad)throw std::invalid_argument("32-bit local event proof currently scopes the fixed TP4 graph");
  const size_t N=events.size();const unsigned long long epochs=static_cast<unsigned long long>(max_sequence)+1;
  std::vector<unsigned char> local(N*ranks,0),writers(N*ranks,0);
  std::vector<unsigned int> local_counts(N,0);
  auto add_writer=[&](EventId event) {
    if(event==EVENT_INVALID_ID)return;
    size_t owner=(event>>32)&0xffff,index=event&0xffffffff;
    bool remote=(event&EVENT_NVSHMEM_TAG)!=0;
    if(owner>=static_cast<size_t>(ranks) || index>=N || (!remote && owner!=static_cast<size_t>(rank))) {bad=1;return;}
    local[owner*N+index]|=remote ? 2 : 1;
    if(!remote)++local_counts[index];
  };
  for(size_t i=1;i<tasks.size();++i) {
    EventId event=tasks[i].trigger_event;
    if(event!=EVENT_INVALID_ID && (event&EVENT_NVSHMEM_TAG) && tasks[i].task_type!=TASK_NVSHMEM_ALLGATHER_STRIDED_PUT)bad=1;
    add_writer(event);
  }
  MPI_Allreduce(&bad,&any_bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
  if(any_bad)throw std::invalid_argument("Invalid event writer identity in32-bit proof");
  MPI_Allreduce(local.data(),writers.data(),static_cast<int>(writers.size()),MPI_UNSIGNED_CHAR,MPI_BOR,MPI_COMM_WORLD);
  for(unsigned char flags:writers)if(flags==3)bad=1;
  if(tasks[0].task_type!=TASK_TERMINATE || tasks[0].dependent_event!=EVENT_INVALID_ID || tasks[1].task_type!=TASK_BEGIN_TASK_GRAPH || events[0].event_type!=EVENT_TERMINATION || events[1].event_type!=EVENT_LAUNCH_DEPENDENT_TASKS || events[1].num_triggers!=1 || events[1].first_task_id!=2 || events[1].last_task_id!=tasks.size() || events.back().event_type!=EVENT_END_OF_TASK_GRAPH || events.back().num_triggers!=1)bad=1;
  for(size_t i=2;i+1<N;++i)if(events[i].event_type!=EVENT_EMPTY)bad=1;
  auto read_event=[&](EventId event,bool guard) {
    if(event==EVENT_INVALID_ID)return;
    size_t owner=(event>>32)&0xffff,index=event&0xffffffff;bool remote=(event&EVENT_NVSHMEM_TAG)!=0;
    if(owner!=static_cast<size_t>(rank) || index>=N || (guard && remote)) {bad=1;return;}
    if(writers[owner*N+index]!=(remote ? 2 : 1))bad=1;
  };
  for(auto const &task:tasks)read_event(task.dependent_event,false);
  for(EventId event:guards)read_event(event,true);
  unsigned long long local_events=0,bound=0;
  for(size_t i=0;i<N;++i)if(writers[rank*N+i]==1) {
    if(events[i].num_triggers<=0 || local_counts[i]!=static_cast<unsigned int>(events[i].num_triggers) || !mpk_local_counter::fits32(static_cast<unsigned long long>(events[i].num_triggers),epochs)) {bad=1;continue;}
    ++local_events;bound=std::max(bound,static_cast<unsigned long long>(events[i].num_triggers)*epochs);
  }
  MPI_Allreduce(&bad,&any_bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
  if(any_bad)throw std::invalid_argument("32-bit local events lack exclusive matching-width accesses or bounded counts");
  host_local_counter_events=local_events;host_local_counter_epochs=epochs;host_local_counter_count_bound=bound;
}
#endif''')
s=one(s,'  size_t local_dependency_bytes = local_dependencies.size() * sizeof(EventId);','''#if MPK_LOCAL_COUNTER_BITS==32
  validate_local_counter_width(all_fulltasks,all_events,local_dependencies,mype,npes,num_workers,num_local_schedulers,num_remote_schedulers,total_num_requests,max_seq_length);
#endif
  size_t local_dependency_bytes = local_dependencies.size() * sizeof(EventId);''');save(p,s)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text();s=one(s,'def _trigger_metadata_mode():','''def _local_counter_bits():
    raw=os.environ.get("MPK_LOCAL_COUNTER_BITS","64")
    if raw not in ("32","64"):raise ValueError("Invalid local_counter_bits")
    bits=int(raw)
    if bits==32:
        if _identity_control()!="zero_split" or os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo":raise ValueError("local_counter_bits requires zero-lending FIFO")
        if not _local_reduce_ready_enabled() or _trigger_metadata_mode() or _single_producer_store() or _fast_empty_signals() or _gpu_local_poll() or _skip_ready_sleep() or _stable_root_assignment() or _zero_static_entry():raise ValueError("local_counter_bits cannot mix with other runtime experiments")
    return bits


def _trigger_metadata_mode():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        "-DMPK_LOCAL_COUNTER_BITS="+str(_local_counter_bits()),''')
s=one(s,'            "trigger_metadata_mode": _trigger_metadata_mode(),','''            "trigger_metadata_mode": _trigger_metadata_mode(),
            "local_counter_bits": _local_counter_bits(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("local_counter_bits",64)!=_local_counter_bits():errors.append("local_counter_bits: incompatible concurrent counter access width")
''')
s=one(s,'  int metadata_mode=MPK_TRIGGER_METADATA_MODE;','''  PyObject *local_word_proof=Py_BuildValue("(iKKK)",static_cast<int>(mpk_local_counter::bits),host_local_counter_events,host_local_counter_epochs,host_local_counter_count_bound);
  PyDict_SetItemString(result,"compiled_local_counter_width",local_word_proof);Py_DECREF(local_word_proof);
  int metadata_mode=MPK_TRIGGER_METADATA_MODE;''');save(p,s)
header=Path(__file__).with_name('local_counter_width.h');save(root/'include/mirage/persistent_kernel/local_counter_width.h',header.read_text());print('Applied scoped matching-width local-counter prototype',root)

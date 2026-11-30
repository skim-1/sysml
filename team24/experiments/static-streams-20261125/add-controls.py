from pathlib import Path
import os,sys
root=Path(sys.argv[1])
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def save(p,s):
 t=p.with_name(p.name+'.stream-tmp');t.write_text(s);os.replace(t,p)
p=root/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
s=one(s,'def _trigger_metadata_mode():','''def _static_stream_mode():
    raw=os.environ.get("MPK_STATIC_STREAM_MODE","0")
    if raw not in ("0","1","2"):raise ValueError("Invalid static_stream_mode")
    mode=int(raw)
    if mode:
        if _identity_control()!="zero_split" or os.environ.get("MPK_QUEUE_POLICY","fifo")!="fifo" or not _stable_root_assignment():
            raise ValueError("static_stream_mode requires stable-root zero-lending FIFO")
        if not _local_reduce_ready_enabled() or _trigger_metadata_mode() or _single_producer_store() or _fast_empty_signals() or _gpu_local_poll() or _zero_static_entry():
            raise ValueError("static_stream_mode cannot mix with other runtime experiments")
    return mode


def _trigger_metadata_mode():''')
s=one(s,'        *runtime_defines[runtime_policy],','''        *runtime_defines[runtime_policy],
        "-DMPK_STATIC_STREAM_MODE="+str(_static_stream_mode()),''')
s=one(s,'            "trigger_metadata_mode": _trigger_metadata_mode(),','''            "trigger_metadata_mode": _trigger_metadata_mode(),
            "static_stream_mode": _static_stream_mode(),''')
s=one(s,'        errors = []\n','''        errors = []
        if saved.get("static_stream_mode",0)!=_static_stream_mode():
            errors.append("static_stream_mode: compiled worker-stream mismatch")
''')
s=one(s,'  int metadata_mode=MPK_TRIGGER_METADATA_MODE;','''#ifdef MPK_STABLE_ROOT_ASSIGNMENT
  const int stream_stable=1;
#else
  const int stream_stable=0;
#endif
  PyObject *stream_proof=Py_BuildValue("(iii)",MPK_STATIC_STREAM_MODE,
      static_cast<int>(MPK_STATIC_STREAM_MODE==2),stream_stable);
  PyDict_SetItemString(result,"compiled_static_stream_mode",stream_proof);Py_DECREF(stream_proof);
  int metadata_mode=MPK_TRIGGER_METADATA_MODE;''');save(p,s)
p=root/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
s=one(s,'#include "queue_ring_index.h"','''#include "queue_ring_index.h"
#include "static_worker_stream.h"
#if MPK_STATIC_STREAM_MODE>0
#if !defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0 || !defined(MPK_EXPLICIT_WORKER_STATE) || MPK_QUEUE_POLICY!=0 || defined(MPK_ZERO_STATIC_ENTRY) || !defined(MPK_STABLE_ROOT_ASSIGNMENT)
#error "Static stream experiment requires stable-root original zero-lending FIFO entry"
#endif
#if !defined(MODE_OFFLINE) || !defined(USE_NVSHMEM)
#error "Static stream experiment supports multi-GPU offline mode only"
#endif
#endif''')
# Override only task-ID acquisition. Descriptor staging and all task execution,
# dependency acquisition, barriers and completion increments stay shared.
s=one(s,'      int queue_idx = 0;\n','''#if MPK_STATIC_STREAM_MODE==2
      // Shared cursor aliases are private to this worker in direct-stream mode:
      // next_pos[0]=next ordinary row, last_pos[0]=current epoch,
      // next_pos[1]=loaded count, last_pos[1]=active,
      // queue_ids[0]=whether the one loaded descriptor is BEGIN.
      // The extra global scheduler producer cursor is otherwise unused here.
      const int control_slot=config.num_local_schedulers+config.num_remote_schedulers;
      const size_t total_tasks=config.all_events[1].last_task_id;
      const size_t rows=mpk_stream::row_count(total_tasks,config.num_workers,worker_id);
      if(threadIdx.x==0) {
        worker_queue_ids[0]=0;
        last_task_pos[1]=1;
        if(last_task_pos[0]==0 || next_task_pos[0]==rows) {
          const unsigned long long next_epoch=last_task_pos[0]+1;
          if(static_cast<size_t>(worker_id)==mpk_stream::control_worker(next_epoch,total_tasks,config.num_workers,config.num_local_schedulers)) {
            // END alone does NOT drain other workers. Every worker retains its
            // own previous-epoch order before reaching this admission point.
            if(last_task_pos[0]) {
              const size_t end=config.num_events-1;
              const EventCounter needed=static_cast<EventCounter>(config.all_event_num_triggers[end])*last_task_pos[0];
              while(ld_acquire_local_dependency_u64(&config.all_event_counters[end])<needed) __nanosleep(10);
            }
            bool more=prepare_next_batch(config);
            if(more) {
              last_task_pos[0]=next_epoch;next_task_pos[0]=0;
              worker_queue_ids[0]=1;
            } else {
              // Publish a failed-next-epoch marker, never a global early exit.
              st_release_gpu_u64(&config.sched_queue_next_free_event_id[control_slot],next_epoch);
              last_task_pos[1]=0;
            }
          } else {
            const EventCounter needed=static_cast<EventCounter>(config.all_event_num_triggers[1])*next_epoch;
            while(true) {
              if(ld_acquire_local_dependency_u64(&config.all_event_counters[1])>=needed) break;
              if(ld_acquire_gpu_u64(&config.sched_queue_next_free_event_id[control_slot])>=next_epoch) {
                // STOP may have overtaken a stale first ROOT read. Reacquire
                // ROOT after acquiring STOP so lagging workers drain all epochs.
                if(ld_acquire_local_dependency_u64(&config.all_event_counters[1])<needed) last_task_pos[1]=0;
                break;
              }
              __nanosleep(10);
            }
            if(last_task_pos[1]) {last_task_pos[0]=next_epoch;next_task_pos[0]=0;}
          }
        }
        if(last_task_pos[1]) {
          next_task_pos[1]=worker_queue_ids[0] ? 1 : mpk_stream::batch_size(rows,next_task_pos[0],TASK_DESCS_BUFFER_LENGTH);
          if(!worker_queue_ids[0]) next_task_pos[0]+=next_task_pos[1];
        }
      }
      __syncthreads();
      if(!last_task_pos[1]) {SM_W_END(1);return;}
      const int num_loaded_tasks=static_cast<int>(next_task_pos[1]);
      assert(num_loaded_tasks>0);
      if(threadIdx.x<num_loaded_tasks) {
        const size_t position=worker_queue_ids[0] ? 1 : mpk_stream::task_position(config.num_workers,worker_id,next_task_pos[0]-num_loaded_tasks+threadIdx.x);
        task_ids[threadIdx.x]=compute_task_id(last_task_pos[0],position);
      }
      __syncthreads();
#else
      int queue_idx = 0;
''')
s=one(s,'      // Load task descs\n','''#endif // direct stream versus ordinary scheduler queue
      // Load task descs
''')
s=one(s,'          } else {\n            bool use_bcast_queue = false;','''          } else {
#if MPK_STATIC_STREAM_MODE!=2
            bool use_bcast_queue = false;''')
s=one(s,'            } while (old != last_event_pos);\n          }','''            } while (old != last_event_pos);
#endif // direct streams retain counters but do not publish scheduler events
          }''')
s=one(s,'''  __shared__ DynamicWorkerShared worker_state;
#endif
#if defined(MPK_DYNAMIC_ROLES) && !defined(MPK_ZERO_STATIC_ENTRY)''','''  __shared__ DynamicWorkerShared worker_state;
#endif
#if MPK_STATIC_STREAM_MODE==2
  // Keep the original grid dimensions visible to unchanged tensor task code.
  if(blockIdx.x>=config.num_workers) return;
  SM_W_START(0);
  execute_worker(config,worker_state);
  SM_W_END(0);
#else
#if defined(MPK_DYNAMIC_ROLES) && !defined(MPK_ZERO_STATIC_ENTRY)''')
s=one(s,'''#endif
}

__global__ __launch_bounds__(WORKER_NUM_THREADS,
                             1) void worker_kernel''','''#endif
#endif // MPK_STATIC_STREAM_MODE
}

__global__ __launch_bounds__(WORKER_NUM_THREADS,
                             1) void worker_kernel''')
s=one(s,'''#if defined(MPK_SKIP_UNUSED_EPOCH_WORK) && (!defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0)''','''#if MPK_STATIC_STREAM_MODE>0
  if(npes!=4 || total_num_requests!=1 || num_workers!=100 || num_local_schedulers!=32 || num_remote_schedulers!=0 || all_fulltasks.size()!=29948 || all_events.size()<3)
    throw std::invalid_argument("Static streams currently require the audited fixed TP4 graph and 100/32 worker/scheduler partition");
  if(all_fulltasks[0].task_type!=TASK_TERMINATE || all_fulltasks[1].task_type!=TASK_BEGIN_TASK_GRAPH || all_events[0].event_type!=EVENT_TERMINATION || all_events[1].event_type!=EVENT_LAUNCH_DEPENDENT_TASKS || all_events[1].num_triggers!=1 || all_events[1].first_task_id!=2 || all_events[1].last_task_id!=all_fulltasks.size() || all_events.back().event_type!=EVENT_END_OF_TASK_GRAPH || all_events.back().num_triggers!=1)
    throw std::invalid_argument("Static stream control events differ from audited protocol");
  if((all_fulltasks.back().trigger_event&0xffffffffull)!=all_events.size()-1 || ((all_fulltasks.back().trigger_event>>32)&0xffffull)!=static_cast<unsigned>(mype) || (all_fulltasks.back().trigger_event&0x1e00000000000000ull))
    throw std::invalid_argument("Static streams require the audited final local END producer");
  for(size_t i=2;i+1<all_events.size();++i)
    if(all_events[i].event_type!=EVENT_EMPTY) throw std::invalid_argument("Static streams support only one full-graph root launch and one end event");
#endif
#if defined(MPK_SKIP_UNUSED_EPOCH_WORK) && (!defined(MPK_ALLOW_ZERO_LENDING) || MPK_LENDING_BLOCKS!=0)''')
save(p,s)
header=Path(__file__).with_name('static_worker_stream.h');save(root/'include/mirage/persistent_kernel/static_worker_stream.h',header.read_text())
print('Applied isolated stable-root and direct-worker-stream prototype',root)

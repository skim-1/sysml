// MPK call-site adapter. The assigned leepoly/sm-profiler source is unmodified.
#pragma once
#ifdef TEAM24_ASSIGNED_SM_PROFILER
#include "sm_profiler.h"
#define TEAM24_WBUF (reinterpret_cast<uint64_t **>(config.profiler_buffer)[0])
#define TEAM24_SBUF (reinterpret_cast<uint64_t **>(config.profiler_buffer)[1])
#ifdef TEAM24_SM_SCHEDULER_ONLY
#define SM_W_START(n) ((void)0)
#define SM_W_END(n) ((void)0)
#define SM_W_INSTANT(n) ((void)0)
#else
#define SM_W_START(n) sm_profiler_event_start(TEAM24_WBUF, n, threadIdx.x == 0)
#define SM_W_END(n) sm_profiler_event_end(TEAM24_WBUF, n, threadIdx.x == 0)
#define SM_W_INSTANT(n) sm_profiler_event_instant(TEAM24_WBUF, n, threadIdx.x == 0)
#endif
#define SM_S_START(n) sm_profiler_event_start(TEAM24_SBUF, n, sm_profiler_get_lane_id() == 0)
#define SM_S_END(n) sm_profiler_event_end(TEAM24_SBUF, n, sm_profiler_get_lane_id() == 0)
#else
#define SM_W_START(n) ((void)0)
#define SM_W_END(n) ((void)0)
#define SM_W_INSTANT(n) ((void)0)
#define SM_S_START(n) ((void)0)
#define SM_S_END(n) ((void)0)
#endif

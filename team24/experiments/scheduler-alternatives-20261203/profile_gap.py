"""Work-bound gap and per-phase accounting from one assigned SM-profiler CSV.

Definitions follow the November trace-attribution study:
  P      = worker blocks recorded (event 0 lifetimes)
  span   = first to last worker/scheduler lifetime timestamp (one GPU clock)
  W      = sum of worker compute ranges (events 8..28 except 19, plus 31 comm)
  bound  = W / P (work-conserving lower bound)
  gap    = span - bound
Each disjoint worker phase sum is divided by P (ms per worker). Phases are
accounting categories, not a causal decomposition.

usage: python profile_gap.py TRACE.csv [TRACE.csv ...] > out.json
"""
import csv, json, sys
from collections import Counter

PHASES = {1: "queue_wait_and_load", 2: "dependency_poll", 7: "local_reduce_dependency_poll",
          30: "block_barrier", 3: "completion_signaling", 19: "steal_decision"}


def analyze(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("block_id", "event_no", "event_type", "start_ns", "end_ns", "duration_ns"):
            r[k] = int(r[k])
    life = [r for r in rows if r["event_type"] == 0 and r["event_no"] in (0, 4)]
    workers = {r["block_id"] for r in rows if r["actor"] == "worker" and r["event_no"] == 0}
    P = len(workers)
    span = max(r["end_ns"] for r in life) - min(r["start_ns"] for r in life)
    sums = Counter()
    for r in rows:
        if r["actor"] != "worker" or r["event_type"] != 0 or r["event_no"] == 0:
            continue
        n = r["event_no"]
        if (8 <= n <= 28 and n != 19) or n == 31:
            sums["compute"] += r["duration_ns"]
        elif n in PHASES:
            sums[PHASES[n]] += r["duration_ns"]
        else:
            sums[f"event_{n}"] += r["duration_ns"]
    per_worker = {k: v / P / 1e6 for k, v in sums.items()}
    bound = per_worker.get("compute", 0.0)
    span_ms = span / 1e6
    return {
        "trace": path, "workers": P, "span_ms": span_ms, "work_bound_ms": bound,
        "gap_ms": span_ms - bound, "utilization": bound / span_ms if span_ms else None,
        "phases_ms_per_worker": per_worker,
        # Event 7 is nested inside event 2 in FIFO worker loops; exclude it.
        "unclassified_ms": span_ms - sum(v for k, v in per_worker.items()
                                         if k != "local_reduce_dependency_poll"),
    }


if __name__ == "__main__":
    print(json.dumps([analyze(p) for p in sys.argv[1:]], indent=1))

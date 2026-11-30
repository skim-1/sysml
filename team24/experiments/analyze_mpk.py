"""Analyze one complete A100 trace known to span less than 2.1 seconds."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("trace", type=Path)
parser.add_argument("--workers", required=True, type=int)
args = parser.parse_args()
if args.workers < 1:
    parser.error("worker count must be positive")
with args.trace.open() as file:
    rows = list(csv.DictReader(file))
if not rows:
    parser.error("empty trace")
origin = int(rows[0]["begin_ts"])
lanes = defaultdict(list)
bounds = []
for row in rows:
    # Align the low 32 bits of the GPU timer across a wrap in a short run.
    start = ((int(row["begin_ts"]) - origin + 2**31) % 2**32) - 2**31
    end = start + int(row["duration_ns"])
    bounds.extend([start, end])
    block = int(row["block_idx"])
    kind = int(row["task_type_id"])
    if block >= args.workers or kind in {10, 200, 201, 202, 203, 204} or end == start:
        continue
    if not 101 <= kind <= 121 or int(row["group_idx"]) != 0:
        parser.error(f"inspect unclassified worker event: {row}")
    lanes[block].append((start, end))
first = min(bounds)
span = max(bounds) - first
if not lanes or not 0 < span < 2**31:
    parser.error("empty compute trace or ambiguous timer window")
height = args.workers * 6 + 75
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 {height}">',
       '<rect width="100%" height="100%" fill="white"/>',
       '<text x="10" y="20">MPK worker compute intervals | one row per worker block</text>']
work = 0
for block, intervals in sorted(lanes.items()):
    intervals.sort()
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        parser.error(f"overlapping compute events on worker {block}")
    for start, end in intervals:
        work += end - start
        x = 15 + 1000 * (start-first)/span
        width = 1000 * (end-start)/span
        svg.append(f'<rect x="{x:.5f}" y="{30+6*block}" width="{width:.5f}" height="5" fill="#205878"/>')
svg.extend([f'<text x="15" y="{height-12}">0 µs</text>',
            f'<text x="1015" y="{height-12}" text-anchor="end">{span/1000:.2f} µs since first event</text></svg>'])
args.trace.with_name("worker-timeline.svg").write_text("\n".join(svg))
ideal = work / args.workers
print(f"Observed trace span: {span/1000:.2f} µs")
print(f"Work / workers: {ideal/1000:.2f} µs")
print(f"Gap over observed window: {(span-ideal)/1000:.2f} µs")
print(f"Worker utilization: {ideal/span:.1%}")

summary = {
    "worker_count": args.workers,
    "total_csv_rows": len(rows),
    "compute_intervals": sum(len(items) for items in lanes.values()),
    "worker_compute_total_ns": work,
    "observed_trace_span_ns": span,
    "work_over_workers_ns": ideal,
    "gap_ns": span - ideal,
    "compute_occupancy": ideal / span,
}
baseline_path = args.trace.with_name("baseline.json")
profiled_path = args.trace.with_name("profiled.json")
if baseline_path.exists() and profiled_path.exists():
    baseline = json.loads(baseline_path.read_text())
    profiled = json.loads(profiled_path.read_text())
    summary["baseline_gpu_elapsed_ms"] = baseline.get("gpu_elapsed_ms")
    summary["profiled_gpu_elapsed_ms"] = profiled.get("gpu_elapsed_ms")
    summary["token_ids_match"] = baseline["token_ids"] == profiled["token_ids"]
args.trace.with_name("analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

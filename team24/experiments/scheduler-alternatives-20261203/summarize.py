"""Summarize run-arm.sh output directories (bare timing runs).

Per invocation: max CUDA-event time over ranks. Per process: median and min
of measured invocations. Also prints tokens and runtime counters.
usage: python summarize.py DIR [DIR ...]   (add --csv to print CSV rows)
"""
import glob, json, os, statistics as st, sys

args = [a for a in sys.argv[1:] if a != "--csv"]
as_csv = "--csv" in sys.argv
if as_csv:
    print("dir,arm,ngpu,n,median_ms,min_ms,mean_ms,tokens,mismatch,stolen,own_skipped,empty_scans")
for d in args:
    d = d.rstrip("/")
    arm = dict(kv.split("=", 1) for kv in open(f"{d}/arm.txt").read().split()) if os.path.exists(f"{d}/arm.txt") else {}
    ranks = sorted(glob.glob(f"{d}/rank*.trials.json"))
    if not ranks:
        tail = open(f"{d}/run.log").read()[-600:].replace("\n", " | ") if os.path.exists(f"{d}/run.log") else ""
        print(f"{d}: NO RESULTS; tail: {tail}")
        continue
    data = [json.load(open(p)) for p in ranks]
    per_rank = [{x["trial"]: x["gpu_elapsed_ms"] for x in r["trials"] if x["measured"]} for r in data]
    keys = sorted(per_rank[0])
    inv = [max(t[k] for t in per_rank) for k in keys]
    tok = json.load(open(f"{d}/output.json"))["token_ids"] if os.path.exists(f"{d}/output.json") else None
    mismatch = "OUTPUT_MISMATCH" in open(f"{d}/run.log").read()
    steal = {}
    for r in data:
        last = [x for x in r["trials"] if x.get("runtime_stats")]
        if last and "work_stealing" in last[-1]["runtime_stats"]:
            for k, v in last[-1]["runtime_stats"]["work_stealing"].items():
                steal[k] = steal.get(k, 0) + v
    if as_csv:
        print(",".join(str(x) for x in [d, arm.get("arm"), arm.get("ngpu"), len(inv),
              f"{st.median(inv):.3f}", f"{min(inv):.3f}", f"{st.mean(inv):.3f}",
              "-".join(map(str, tok or [])), mismatch,
              steal.get("stolen", ""), steal.get("own_skipped", ""), steal.get("empty_scans", "")]))
    else:
        extra = f" steal(last trial, all ranks)={steal}" if steal else ""
        print(f"{d}: arm={arm.get('arm')} n={len(inv)} median={st.median(inv):.3f} "
              f"min={min(inv):.3f} tokens={tok} mismatch={mismatch}{extra}")

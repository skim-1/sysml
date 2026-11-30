import csv
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
p=Path("outputs/first-run")
rows=list(csv.DictReader((p/"profile.csv").open()))
origin=int(rows[0]["begin_ts"])
lanes=defaultdict(list)
starts=[]
ends=[]
for row in rows:
    start=((int(row["begin_ts"])-origin+2**31)%2**32)-2**31
    duration=int(row["duration_ns"])
    starts.append(start)
    ends.append(start+duration)
    if int(row["block_idx"])<96 and 101<=int(row["task_type_id"])<=121:
        lanes[int(row["block_idx"])].append((start,duration))
first=min(starts)
fig,ax=plt.subplots(figsize=(12,6),layout="constrained")
for block, intervals in lanes.items():
    ax.broken_barh([((start-first)/1e6,duration/1e6) for start,duration in intervals],(block-.42,.84),facecolors="#256382",linewidth=0)
ax.set(xlabel="Time since first recorded event (ms)",ylabel="Worker block",ylim=(-1,96),xlim=(0,(max(ends)-first)/1e6))
ax.set_title("Qwen3-8B · one A100 40 GB · 96 workers\n36 prompt tokens + 3 generated tokens",loc="left")
ax.set_yticks([0,24,48,72,95])
ax.spines[["top","right"]].set_visible(False)
fig.savefig(p/"worker-timeline.png",dpi=180)

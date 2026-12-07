"""Pre-read every file the benchmark runs touch, in parallel, so the compute
node's page cache serves Python imports, JIT header includes and weights.

On 2026-12-03 pscratch small-file reads took ~250 ms each (large-file
throughput was normal), which made `import torch` take minutes per rank.
Run once per allocation on the compute node before any benchmark process.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.environ["PSCRATCH"], "team24-mpk")
DIRS = [
    os.path.join(ROOT, "env"),
    os.path.join(ROOT, "multigpu-deps"),
    os.path.join(ROOT, "sysml", "python"),
    os.path.join(ROOT, "sysml", "include"),
    os.path.join(ROOT, "sysml", "deps", "cutlass", "include"),
    os.path.join(ROOT, "sysml", "deps", "cutlass", "tools", "util", "include"),
    os.path.join(ROOT, "sysml", "deps", "json", "include"),
    os.path.join(ROOT, "sysml", "demo", "qwen3"),
    os.path.join(ROOT, "sm-profiler"),
    os.path.join(os.environ["PSCRATCH"], "huggingface"),
]


def walk(d):
    for base, _, files in os.walk(d, followlinks=False):
        for f in files:
            yield os.path.join(base, f)


def read(path):
    try:
        with open(path, "rb") as fh:
            while fh.read(16 << 20):
                pass
        return 1
    except OSError:
        return 0


t = time.time()
with ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 256) as pool:
    n = sum(pool.map(read, (p for d in DIRS for p in walk(d)), chunksize=64))
print(f"prewarm: read {n} files in {time.time() - t:.0f} s", flush=True)

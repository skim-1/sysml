"""Copy the conda env, NVSHMEM deps and the MPK tree to node-local /tmp.

On 2026-12-03 every file open on pscratch cost ~100 ms of metadata latency,
so `import transformers` (which opens thousands of model files) took minutes
per rank even with warm data. Running from tmpfs removes that cost. Copies
run in parallel threads; symlinks are recreated as symlinks.

usage: python stage_local.py DEST   (e.g. /tmp/t24)
"""
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.environ["PSCRATCH"], "team24-mpk")
DEST = sys.argv[1]
TREES = [
    ("env", None),
    ("multigpu-deps", None),
    ("sysml/python", None),
    ("sysml/include", None),
    ("sysml/demo/qwen3", None),
    ("sysml/deps/cutlass/include", None),
    ("sysml/deps/cutlass/tools/util/include", None),
    ("sysml/deps/json/include", None),
]
SKIP_DIRS = {"__pycache__"} if os.environ.get("STAGE_SKIP_PYCACHE") else set()


def jobs():
    for rel, _ in TREES:
        src_root = os.path.join(ROOT, rel)
        for base, dirs, files in os.walk(src_root):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            out = os.path.join(DEST, os.path.relpath(base, ROOT))
            os.makedirs(out, exist_ok=True)
            for d in dirs:
                s = os.path.join(base, d)
                if os.path.islink(s):
                    yield s, os.path.join(out, d)
            for f in files:
                yield os.path.join(base, f), os.path.join(out, f)


def copy(pair):
    src, dst = pair
    try:
        if os.path.islink(src):
            if not os.path.lexists(dst):
                os.symlink(os.readlink(src), dst)
        else:
            shutil.copy2(src, dst)
        return 1
    except OSError as e:
        print(f"copy failed: {src}: {e}", file=sys.stderr)
        return 0


t = time.time()
with ThreadPoolExecutor(max_workers=256) as pool:
    n = sum(pool.map(copy, jobs(), chunksize=32))
print(f"stage_local: copied {n} entries to {DEST} in {time.time() - t:.0f} s", flush=True)

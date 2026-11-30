"""CPU validation; does not import CUDA/Mirage or claim GPU correctness."""
import argparse
import ast
import collections
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import types
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("A C++17 compiler is required")
    report = {"gpu_validated": False, "graphs": []}
    with tempfile.TemporaryDirectory(prefix="mpk-queue-test-") as tmp:
        exe = str(Path(tmp) / "test")
        subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-fsanitize=undefined", "-I", str(root / "include"),
                        str(root / "tests/queue_policy_test.cc"), "-o", exe], check=True)
        subprocess.run([exe], check=True)
        if args.graphs:
            for path in sorted(args.graphs.glob("*-task_graph_*.json")):
                graph = json.loads(path.read_text())
                tasks, events = graph["all_tasks"], graph["all_events"]
                rank = int(re.search(r"task_graph_(\d+)", path.name)[1])

                def local_event(event):
                    if event == 0x7ffffffffffffffe or event & 0x1e00000000000000:
                        return -1
                    if (event >> 32) & 0xffff != rank:
                        return -1
                    index = event & 0xffffffff
                    assert index < len(events)
                    return index if events[index]["event_type"] == 900 else -1

                deps = [(local_event(t["dependent_event"]), local_event(t["trigger_event"]))
                        if t["task_type"] >= 100 else (-1, -1) for t in tasks]
                payload = f"{len(tasks)} {len(events)}\n" + "".join(
                    f"{a} {b}\n" for a, b in deps)
                result = subprocess.run([exe, "graph"], input=payload, text=True,
                                        capture_output=True, check=True)
                priorities = [int(x) for x in result.stdout.split()]
                # Independent event-node topological implementation.
                n = len(tasks)
                edges = [[] for _ in range(n + len(events))]
                degree = [0] * len(edges)
                for i, (wait, signal) in enumerate(deps):
                    for a, b in ([(n + wait, i)] if wait >= 0 else []) + (
                            [(i, n + signal)] if signal >= 0 else []):
                        edges[a].append(b)
                        degree[b] += 1
                queue = collections.deque(i for i, d in enumerate(degree) if d == 0)
                order = []
                while queue:
                    i = queue.popleft()
                    order.append(i)
                    for j in edges[i]:
                        degree[j] -= 1
                        if degree[j] == 0:
                            queue.append(j)
                assert len(order) == len(edges), f"cycle: {path}"
                expected = [0] * len(edges)
                for i in reversed(order):
                    expected[i] = int(i < n) + max((expected[j] for j in edges[i]), default=0)
                assert priorities == expected[:n], path
                row = {"file": path.name, "tasks": n, "events": len(events),
                       "max_local_priority": max(priorities)}
                report["graphs"].append(row)
                print("PASS:", row)

    # Exercise actual compile-command and metadata functions without importing
    # Torch/CUDA. Preserve and restore the caller's policy environment.
    source = root / "python/mirage/mpk/persistent_kernel.py"
    tree = ast.parse(source.read_text())
    compile_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                      and n.name == "get_compile_command")
    config_helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.lineno < 130]
    namespace = {"os": os, "_detect_cxx_standard": lambda: "-std=c++17",
                 "_spec_decode_enabled": lambda _: False}
    exec(compile(ast.Module(body=config_helpers + [compile_fn], type_ignores=[]), str(source), "exec"), namespace)
    class Fake:
        mode = "offline"
        max_num_batched_requests = max_num_batched_tokens = max_tokens_per_request = 1
        max_num_pages = page_size = max_seq_length = 16
        kv_groups = [object()]
        meta_tensors = {}
    fake = Fake()
    fn = namespace["get_compile_command"]
    kwargs = {name: "/unused" for name in inspect.signature(fn).parameters}
    kwargs.update(mpk=fake, target_cc=80, profiling=False, use_nvshmem=False,
                  num_workers=96, num_local_schedulers=48, num_remote_schedulers=0,
                  use_cutlass_kernel=True, test_mode=False)
    previous = os.environ.get("MPK_QUEUE_POLICY")
    try:
        for policy, code in (("fifo", 0), ("ready", 1), ("ready_priority", 2), ("published_bitmap", 3)):
            os.environ["MPK_QUEUE_POLICY"] = policy
            cmd = fn(**kwargs)
            assert f"-DMPK_QUEUE_POLICY={code}" in cmd
        os.environ["MPK_QUEUE_POLICY"] = "invalid"
        try:
            fn(**kwargs)
            raise AssertionError("invalid policy was accepted")
        except ValueError:
            pass
    finally:
        if previous is None:
            os.environ.pop("MPK_QUEUE_POLICY", None)
        else:
            os.environ["MPK_QUEUE_POLICY"] = previous
    report["compile_flag_checks"] = "passed"
    print("PASS: all policy compile flags and invalid-policy rejection")

    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and any(isinstance(f, ast.FunctionDef) and f.name == "_save_kernel_metadata"
                       for f in n.body))
    methods = [f for f in cls.body if isinstance(f, ast.FunctionDef)
               and f.name in ("_save_kernel_metadata", "_validate_kernel_compatibility")]
    metadata_ns = {"os": os, "json": json}
    exec(compile(ast.Module(body=config_helpers + methods, type_ignores=[]), str(source), "exec"), metadata_ns)
    fake.num_workers = 96
    fake.num_local_schedulers = 48
    fake.num_remote_schedulers = 0
    fake.world_size = 1
    fake.mpi_rank = 0
    fake.target_cc = 80
    fake._model_tensors = {}
    previous = os.environ.get("MPK_QUEUE_POLICY")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "metadata.json")
            os.environ["MPK_QUEUE_POLICY"] = "fifo"
            metadata_ns["_save_kernel_metadata"](fake, path)
            metadata_ns["_validate_kernel_compatibility"](fake, path)
            fake.num_workers = 100
            try:
                metadata_ns["_validate_kernel_compatibility"](fake, path)
                raise AssertionError("wrong worker count accepted")
            except ValueError as exc:
                assert "num_workers" in str(exc)
            finally:
                fake.num_workers = 96
            saved = json.loads(Path(path).read_text())
            saved.pop("queue_policy")
            Path(path).write_text(json.dumps(saved))
            metadata_ns["_validate_kernel_compatibility"](fake, path)
            os.environ["MPK_QUEUE_POLICY"] = "ready_priority"
            try:
                metadata_ns["_validate_kernel_compatibility"](fake, path)
                raise AssertionError("FIFO kernel accepted for ready_priority")
            except ValueError as exc:
                assert "queue_policy" in str(exc)
    finally:
        if previous is None:
            os.environ.pop("MPK_QUEUE_POLICY", None)
        else:
            os.environ["MPK_QUEUE_POLICY"] = previous
    report["metadata_policy_checks"] = "passed"
    print("PASS: metadata rejects mismatched policies; old FIFO metadata accepted")

    class MockProfiler:
        def __init__(self, *args):
            self.event_names = {}
        def register_event(self, index, name):
            assert 0 <= index < 32, "assigned profiler supports only IDs 0..31"
            self.event_names[index] = name
        def get_buffer_ptr(self):
            return 0
    mock_torch = types.SimpleNamespace(tensor=lambda *a, **k: None, uint64=object())
    mock_profiler = types.SimpleNamespace(SmProfiler=MockProfiler)
    adapter = root / "demo/qwen3/assigned_sm_adapter.py"
    adapter_ns = {}
    with patch.dict("sys.modules", {"torch": mock_torch, "sm_profiler": mock_profiler}):
        exec(compile(adapter.read_text(), str(adapter), "exec"), adapter_ns)
        worker, scheduler, _ = adapter_ns["create_profiles"](96, 12, combined=True)
        assert worker.event_names[7] == "worker_local_dependency_poll"
        assert scheduler.event_names[7] == "scheduler_prepare_batch"
    report["assigned_profiler_registration"] = "passed"
    print("PASS: profiler IDs within bounds and actor-specific selection label")
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

# Reproducing the MPK scheduler study

See the [full documentation index](docs/README.md), [step-by-step setup](docs/SETUP_PERLMUTTER.md), and [run/analysis guide](docs/RUN_AND_ANALYZE.md) for the expanded instructions.

This repository preserves Team 24's dense-model MPK study. It does not submit
GPU jobs automatically. Run GPU commands inside your own allocation.

## Source versions

The root starts from Mirage commit `4d09bbadc465b50e9bc014095305c76d804da421`.
Fifteen source files are overlaid byte for byte from the saved
`zero-split-confirmation-20261123` executed-source snapshot. Their expected
hashes are in `package-manifest.json`. This configuration is an opt-in FIFO
implementation comparison; the default remains FIFO. Tests at the root have
been adapted to this snapshot's configuration helpers and ordering API.

`local-worktree/` preserves the earlier locally edited files and original
tests. `experiments/` preserves separate source previews, executed snapshots,
patches, launch scripts and analysis programs. These alternatives must not be
combined by copying all of their headers into the root.

## CPU checks

Python 3 and a C++17 compiler are required. From the repository root run:

```bash
python3 tests/check_queue_policy.py
python3 tests/check_dispatch_order.py
python3 tests/check_fixed_head_partitions.py
python3 tests/check_local_reduce_ready.py
python3 tests/check_runtime_alternatives.py
```

These validate algorithms, flags, cache compatibility and a simulated role
protocol. They do not validate CUDA execution or NVSHMEM memory visibility.

## GPU environment

Follow the upstream [installation instructions](../INSTALL.md), initialize
the submodules, and build this source with your compatible CUDA/PyTorch
toolchain. The later Perlmutter studies used four A100s on one NVLink node,
CUDA 12.9, OpenMPI 5.0.7 and NVSHMEM 3.5.21. The initial one-GPU toolchain was
different. Do not mix those software eras in a scaling claim.

The assigned profiler is the unchanged
[leepoly/sm-profiler](https://github.com/leepoly/sm-profiler) at commit
`71fb1c1629ded75ada34422951f264aa2f3a0832`. Build its CUDA component for
`sm_80`, install its Python decoder, and supply its CUDA include directory
when collecting separate instrumented runs. It is not vendored here.

The helper below runs one fresh reference or candidate process group, builds
a new library, and records outputs. It requires an already activated model
environment, MPI/NVSHMEM, weights and a four-GPU allocation:

```bash
bash team24/scripts/run-confirmed-fifo.sh reference /absolute/new/reference
bash team24/scripts/run-confirmed-fifo.sh candidate /absolute/new/candidate
```

The publication helper is newly packaged and has only received local syntax
validation; it has not been GPU-rerun. The historical executed commands are
in `experiments/zero-split-confirmation-20261123/run-confirmation.sh` and
`submitted-script.sh`. They contain site-specific scratch paths, allocation
settings and cached-library locations. Adapt these explicitly before use.
Referenced raw traces, snapshots, model weights and compiled libraries are
not included in this repository. Historical report image links may refer to
those omitted artifacts; selected figures are in `figures/`.

## Workload and measurement

Qwen/Qwen3-8B, batch one, the raw string `"Explain how a GPU executes tasks. "`
repeated twelve times, 115 chat-formatted input tokens, three generated tokens,
and seventeen graph passes. Both cases use 100 workers, eight scheduler CTAs,
100 LM-head partitions, two receive buffers and the local-reduction readiness
guard. Candidate settings are `dynamic_state`, `zero_split`, zero loans,
no unified worker entry and no chunked handoff.

The saved six-pair confirmation used ten warmups and thirty measured
invocations per process, with counterbalanced process order. Each invocation
uses the maximum rank-local CUDA-event duration across four ranks. These are
full prefill/decode invocation times, not single-layer times. The independent
replicates are process pairs, not individual GPU ranks or repeated invocations.

Separate assigned-profiler captures explain behavior and check task ownership.
Instrumentation perturbs execution. Its worker-phase sums and critical-path
bounds are not predictions for uninstrumented speedup.

## Results and status

The saved confirmation is 156.333 ms versus 153.814 ms, a 1.61% lower median
latency on the fixed workload. Mean paired benefit is 2.162 ms with descriptive
95% t interval [0.840, 3.484] ms over six pairs. All 2,328 saved rank-trial
numerical records passed. This is agreement with the tested FIFO reference,
not an independent complete-model reference proof.

Both graphs and FIFO worker assignments match, and role counters are zero.
The internal cause of the benefit remains unisolated. No tested new task-order
policy established a reliable win over FIFO. The result has not been shown
across models/batches and does not meet the later stricter two-positive-
twelve-pair rule. The last deferred-acquire study was canceled during its
confirmation; it supplies no completed performance result. Further searching
remains stopped. See [the consolidated findings](FINDINGS.md).

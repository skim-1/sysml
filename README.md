# Team 24 MPK scheduler overhead study

Arnav Kaul, Sunny Kim, Ravnoor Bedi and Aadi Singla. Cornell CS 5470.
Advisor: Byungsoo Oh.

We investigate in-kernel scheduler overhead in Mirage Persistent Kernel (MPK)
on dense Qwen3-8B using one and four A100s. This is the dense-model scope of
the megakernel assignment; FlashMoE provides the motivating MoE comparison.

## Result

A FIFO-preserving runtime configuration measured **1.61% lower median
invocation latency**, 156.333 ms versus 153.814 ms, in six fresh four-GPU
process pairs on one fixed workload. No scheduler blocks were borrowed in
that configuration. Its internal performance mechanism is **not isolated**.
No tested replacement task-ordering policy established a reliable win over
FIFO. The full two-model/batch-size evaluation matrix remains incomplete.

![Six-pair confirmation](team24/figures/confirmation-latency.png)

## Start here

- [Documentation index](team24/docs/README.md)
- [Full project history with charts](team24/docs/PROJECT_HISTORY.md) — [Word](team24/docs/project-history.docx) or [PDF](team24/docs/project-history.pdf)
- [Perlmutter setup step by step](team24/docs/SETUP_PERLMUTTER.md)
- [Run, profile and analyze the experiments](team24/docs/RUN_AND_ANALYZE.md)
- [Every changed implementation/test file](team24/docs/CODE_MAP.md)

- [Findings and limitations](team24/FINDINGS.md)
- [Source versions, CPU checks and GPU reproduction](team24/REPRODUCING.md)
- [Experiment archive](team24/experiments/)
- [Confirmed experiment report](team24/experiments/zero-split-confirmation-20261123/README.md)
- [Saved numerical confirmation](team24/experiments/zero-split-confirmation-20261123/holdout-summary.json)
- [Root source provenance and archived-file hashes](team24/package-manifest.json)
- [Original Mirage README](README.mirage.md) and [installation](INSTALL.md)

## Repository layout

| Location | Contents |
|---|---|
| `include/mirage/persistent_kernel/` | MPK worker/scheduler implementation and profiler hooks. |
| `python/mirage/mpk/` | Runtime compilation, configuration, ordering and export. |
| `demo/qwen3/` | Model runner, benchmark options and assigned-profiler adapter. |
| `tests/check_*.py` | CPU configuration, algorithm and protocol checks. |
| `team24/experiments/<study>/` | Historical policies, exact scripts, patches, source snapshots and compact summaries. |
| `team24/local-worktree/` | Earlier local edits and original tests, preserved separately. |
| `team24/workspace-scripts/` | Initial setup and analysis/document helper scripts. |
| `team24/scripts/` | Newly packaged reference/candidate launch helper. |

The root is Mirage commit `4d09bbadc465b50e9bc014095305c76d804da421`
plus the fifteen source files from the saved confirmed experiment. These
fifteen files are preserved byte for byte. CPU tests were adapted to the
snapshot's API; this packaging did not launch new GPU experiments.

## Explored alternatives

Ready-first selection, producer priority, local readiness bitmaps, static
critical-path ordering, dynamic scheduler/worker lending, bounded handoff,
worker/scheduler resource counts, a coarse graph-admission hierarchy and
runtime/compiler micro-optimizations. Cross-worker stealing was analyzed
but not implemented or benchmarked. The final deferred-acquire study was
canceled during confirmation and has no completed performance result.

The archive includes unsuccessful prototypes and intermediate bug fixes.
They are separate experiments, not a single patch to apply together.
Historical reports can contain interpretations later corrected in the
consolidated findings. Original launch scripts contain Perlmutter-specific
scratch paths and allocation settings; read the reproduction guide first.

Raw GPU traces, tensor snapshots, compiled libraries, model weights and
large evidence bundles are intentionally not committed. Selected plots and
compact timing/validation summaries are included. The assigned unchanged
[SM profiler](https://github.com/leepoly/sm-profiler) is pinned at
`71fb1c1629ded75ada34422951f264aa2f3a0832`; it is an external dependency.

## Attribution

Mirage is from [mirage-project/mirage](https://github.com/mirage-project/mirage).
Its source and existing [LICENSE](LICENSE) are retained. Original upstream
history is preserved so the project changes can be reviewed against the
pinned baseline. Experimental results are workload-specific; instrumented
trace accounting is not an uninstrumented speedup prediction.

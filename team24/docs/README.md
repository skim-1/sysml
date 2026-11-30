# Project documentation

Start with the full history to understand the project, then use the setup and
run guides when reproducing it. The report preserves the findings through
November 27; these repository guides were added on November 30. No new GPU
experiments were performed to publish them.

| Document | What it explains |
| --- | --- |
| [Complete project history](PROJECT_HISTORY.md) | Assignment, model, workers, profiling, charts, experiments, bugs, results, limits and presentation Q&A. |
| [Word report](project-history.docx) | The checked 23-page report, with its seven figures and twelve tables. |
| [PDF report](project-history.pdf) | A fixed-layout copy of the same report. |
| [Perlmutter setup](SETUP_PERLMUTTER.md) | SSH, directories, GPU allocation, Python/CUDA, MPI/NVSHMEM, weights and the assigned profiler. |
| [Running and analyzing](RUN_AND_ANALYZE.md) | CPU checks, reference/candidate runs, timing statistics, correctness, traces and Nsight. |
| [Code map](CODE_MAP.md) | All 32 audited implementation/test paths and links to their locations. |
| [Consolidated findings](../FINDINGS.md) | The short, defensible results summary. |
| [Reproduction overview](../REPRODUCING.md) | Frozen source version, workload and experimental design. |
| [Experiment archive](../experiments/) | Original scripts, patches, separate prototypes and compact summaries. |

The report's original `outputs/<study>` references correspond to
`team24/experiments/<study>` here. Large raw traces, numerical tensor snapshots,
compiled libraries and weights remain outside Git. The analysis guide explains
which summaries can be checked from this checkout and which require that data.

The documents distinguish recorded historical commands from adapted setup
examples. An adapted command in a guide is not a claim that it was executed
again during documentation work.

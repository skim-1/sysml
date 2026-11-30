# Scheduler configuration experiment — prepared

Status: CUDA compile checks passed for all four modes. GPU experiment has not started.

This follows the negative scheduler-outlining result. It changes how the configuration reaches the outlined scheduler; tensor computation and FIFO ordering stay fixed.

| Case | Scheduler instructions | Scheduler static local loads | Entry stack bytes |
|---|---:|---:|---:|
| control | inlined | inlined | 896 |
| value | 3480 | 124 | 1264 |
| reference | 3888 | 309 | 1416 |
| gridreference | 3920 | 32 | 864 |

These are static counts across all generated paths. They do not measure executed loads, identify a hardware bottleneck, or predict a speedup. The simple reference increases local loads; the grid-constant reference reduces them. Both distinct variants remain eligible so screening is not based on a presumed outcome.

Protocol: 35 uninstrumented processes, including three separate screens per candidate and 12 fresh paired comparisons against the exact cached incumbent. Then two separate assigned SM-profiler captures. Expected total: 5,688 rank-trial checks. Any positive result needs an independent second-allocation replication with the same libraries.

# Per-worker completion coalescing: ruled out by the graph

The read-only audit finds **zero removable local atomic updates** across17epochs on allfourranks. For each ordinary local event,each worker has exactlyone producer. There are16,121eligible local completions perrank/epoch and16,121distinct(event,worker)groups. Every grouping weight is1.

The grouping and weights are unchanged under all observed FIFO rotor permutations,and match the static row-slot partition. Therefore,deferring a worker's updates until its last producer for an event would remove nothing on this workload. No policy implementation or GPU benchmark is warranted for this variant.

This rules out grouping WITHIN a worker. It does not rule out a more expensive tree across workers,whose additional counters,synchronization and memory-ordering costs would need a separate justification. No such tree is implemented or claimed faster.

Source:validated17-pass assigned-profiler replay and task graph from study52profile-reference. This is an opportunity audit,not a measurement of atomic execution time. The retained JSON contains every epoch/rank count.

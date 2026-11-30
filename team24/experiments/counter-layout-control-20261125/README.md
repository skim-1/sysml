# Equal-allocation control — compiled,not GPU-tested

Current GPUstudy54changes counter spacing and the counter allocation size together. This control keeps the same requested1,451,264bytes as128-byte spacing while storing logical counters contiguously. Both modes use the same8-byte view and RuntimeConfig layout. It can distinguish counter address mapping from effects on later allocations.

Mode3is unchanged128-byte spacing;mode4reserves the same capacity but uses identity indexing. Existing FIFO,graph,tensor computation,event IDs,scopes and barriers remain unchanged. Untimed counter diagnostics copy the same physical capacity before exporting logical values.

CPUproperty tests and actual scope/cache guards pass. Both full CUDApreflights pass. Persistent entries have21,288staticinstructions and matching resource counts. NoGPUexperiment exists for this control. Source is isolated from active54;parent hashes and121task files were verified unchanged.

If54shows a reliable gain,the priority is independent exact-library replication55. This control is a later causal comparison;it doesnot replace confirmation against the incumbent or establish hardware contention by itself.

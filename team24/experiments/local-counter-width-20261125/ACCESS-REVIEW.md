# Counter access review

The frozen runtime has two active local-read paths:ordinary dependency polling andthe local-reduction readinessguard. Both use the new localword helpers. Normal localcompletion signaling uses the new matching-widthatomic. The existing acquire.sys/release.gpu scopes and compiler memory clobbers remain.

The ready-first scan is compiledout by MPK_QUEUE_POLICY=0. Fastempty signaling,singleproducerstores,trigger-metadata variants and GPUlocalpoll experiments are rejected in32-bit mode. Those sourcebranches stillcontain64-bit operations butcannotexecute inthisscopedbinary. Queuecursors andother runtime atomics remain64-bit.

Remote dependent events use unchanged nvshmem_signal_wait_until(uint64_t*). Generatedtask301 calls nvshmem_allgather_strided_put with the originalall_event_counters pointer andtargetGPU;the unchanged ampere/allreduce.cuh uses nvshmemx_signal_op(uint64_t*). Actualstartup MPIwriter-class exchange verifies no physical(owner,index)counterhasbothlocalandremote writers,checksremote writer tasktypes andvalidatesallreadclasses.

prepare_kernel clears full64-bit slots beforepersistentexecution. Snapshot memcpy reads64-bit slots onlyafterexecutioncompletes. The physicalslot isnotreadwide concurrently withnarrowlocalupdates. Theguardedmode leaves theupperwordzero;counteroracle comparesall64bits.

FullCUDAbothmodes compile. SASS confirms generic localacquiresbecomeLD.E.STRONG.SYS (no64datasize),localcompletionusesATOM.E.ADD.STRONG.GPU,while64-bitNVSHMEM/queueoperationsremain. Everyotherdefault64instructionmatches34except19assertionlineimmediatesverifiedagainstsamelines. The source/graph guards arelimitedtothefixedTP4 workload;GPU numericalvalidation remainsrequired.

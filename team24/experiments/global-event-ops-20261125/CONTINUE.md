Latest verification (Nov25,09:17PST):39dependency-mask1 completed and640numerical/configchecks passed;mask2nowrunning.36report/plots/ZIPcomplete;SHA60e94b44bcf35f4ddb6018a24427f5b42c11db4c4fd0229875da1e766bbba50e verifiedremote. Livejob61985360,nid200396,ownerexec21604,postPID1866;do not restartorlaunchanotherallocation. Goalstillactive.

# Continue active speedup search

The goal remains active. No NEW confirmed gain yet; the old approximately1.6% gain is the incumbent. No attention, GEMM, tensor-math or tile changes. Fixed Qwen3-8B,115formatted prompt tokens,3generated tokens,17passes,TP4on4A100s,100workers/8schedulerCTAs,100headpartitions,2communicationbuffers/localguard.

SSH socket: /tmp/team24-mpk-runtime-v12; user rb895@perlmutter.nersc.gov.

LIVE study39: runs/packed-task-counts-20261125-39, job61985360, node nid200396, owner exec21604, postprocessPID1866. Running initial compile/reference stages. Do not launch anotherGPUallocation. Run exact fixed protocol tocompletion; neverrestartinplace fromobservationtimeout. Three masks cache dependency/trigger/both counts inside128-byte prefetched descriptors. FourCUDApreflights passed; all three generated streams distinct. Static global LDG.E sites151control,149dependency/trigger,147both; static counts are not speedups. Same registers/shared/stack. Source17filesmatchlocally/remotely;121task filesunchanged. Host count/variant/index/roundtrip guards and compiled mask/size128/offset8/maxcount100/maxvariant2 witnesses required. Initialhost/devicehelpercompileerrorfixed; failedlogretained. Three screens per candidate,12freshcounterbalancedpairs,2assignedSMcaptures;expected6168checks.

Completed36: runs/global-event-ops-20261125-36, job61983890/nid001048 released, owner21370 finishedexit0. Selected explicit-global atomic mask1: meanpairedbenefit0.272100ms,95%interval[-0.166137,0.710336]ms. NOreliablegain; incumbentunchanged. All6168checks pass. Sourcefreeze18files,160libraryhashes,8rawSMtraces done. PostprocessPID2106563 finishing CPUbounds/ownership. Need finalcollect/plots/report/ZIP/remoteSHAverification. Prepared write-report.py supports this case; expectedcount fromeffective-plan.

Completed34:6808checks,hoist benefit0.10845ms,95%interval[-0.43207,0.64898],no reliablegain. ZIP SHA58fe274a80f56ea13cc3d08a4b20a18d6de315d1f300009d21d31a8cb95ac90e verifiedremote.

38configstorage:fourCUDApreflightspass;grid=control,both=byref. Byrefadds8instructions,noresource/copyreduction established. GPUtestdeferredin favor39. No latencyresultfor38.

Read-only futureaudit: in34reference,244tasktemplates/rank (4148of430729localwaitinstances,0.96%) haveobservedsame-workerprecedingproducers inall17passes. Their recordedpollaggregate/100workers is0.060–0.062ms. Not a generalstaticproof orrecoverablewalltime; no elisionimplemented. See same-worker-dependency-audit.json in39.

After39holdout: positive lower95%pairedinterval triggers prepare-replication.py, which creates41 onanotherallocation/node and reusesEXACTcompiledlibraries.12freshreversedcounterbalancedpairs,4000checks. Positive independentreplication required beforegoalcomplete. Otherwisekeepincumbent/searchactive. No speedupfromscreens/medianalone orinstrumentedbounds.

LocalPython work/plot-env/bin/python. Remote /pscratch/sd/r/rb895/team24-mpk/env/bin/python. Source activate-multigpu.sh forCUDA12.9; defaultCUDA13conflicts. Do not editexecutedGPUsource/driver. Analysis/report scripts maychange.

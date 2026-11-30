# Live continuation — November25

Goal remains active: find a NEW verified speedup over the current zero-lending FIFO incumbent. Do not count the earlier1.6% improvement or a screening median. No attention/GEMM/tensor math/tiling changes. Fixed Qwen3-8B,TP4,115-token prompt,3generated,17passes,100workers/8schedulerCTAs,100headpartitions,B2/localguard.

SSH socket /tmp/team24-mpk-runtime-v12; user rb895@perlmutter.nersc.gov.

## LIVE GPU42
Remote /pscratch/sd/r/rb895/team24-mpk/runs/role-outlining-20261125-42. Job61986829,nid001064,ownerexec71669,postprocessPID762157. All3initial variant gates passed;960checks across6completedcases. Separate screens are finishing;then12freshpairs and2assignedSMcaptures. Expected6168checks. Only oneGPUallocation at a time. Never restartinplace onobservationtimeout.

Modes0original,1out-of-line lender,2out-of-line scheduler,3both. Alltaskmath/runtime-layout/FIFO/worker assignments unchanged. Cold lender branch cannotexecuteonvalidzero-borrowerlaunch. Actualseparatefunctionsymbolsverified. Mainentry staticinstructions21288control,11352lender,18104scheduler,8232both;previousstatic-entrydiagnostic11216(notGPUcandidate). Stackgrows896→2008forlender and1264forscheduler;REG255/SHARED2288unchanged. Smallerentry is not proof of a runtime gain or instruction-cache bottleneck. Source17files local/remotehashagree;121task filesunchanged.

If42lower95%pairedCI>0:finishallchecks/profiles,freeze,thenprepare-replication.py creates43withEXACTcachedlibraries,12freshreversedcounterbalancedpairs,4000checks,newallocationexcludesnid001064. Positiveindependentreplicationrequiredforgoalcomplete. Otherwiseconsider46afterpreflight and42release.

## LIVE CPU46
Remote runs/poll-backoff-20261125-46;preflightPID916513. Modes0original10ns afterread,1noFAILEDsleep,2FAILED50ns,3FAILED200ns,4progress-reset10ns/exponentialcap200ns. OriginalSUCCESS10ns sleep isretained. Acquireload/scopes,localguard,NVSHMEMwaits,CTAbarriers,allmathandFIFO unchanged. NoGPUbuffers/layoutchanges. ActualsharedCPU/CUDAhelper tests andscope/cacheguards pass. FullCUDApreflight5cases running. Source18files frozen,parent34immutable,121task filesunchanged. GPU/replicationprotocolpreparedlocally/remotely;expected6648checksifall4variantsdistinct. Need CUDAaudit/dedup,sourcehashagreement,copyanalysishelpersbeforeGPUlaunch. Positive46requires47replication. NoGPUjobfor46yet.

## Completed39
Descriptorcountcaching:job61985360/nid200396released,6168checks pass,source17files frozen,alltrace/ownershipcheckscomplete.12freshpairs meanbenefit−0.429096858ms,95%interval[-1.535042782,+0.676849067]ms. No reliablegain;incumbent unchanged. Report/charts/source/CSV/ZIPdone;ZIPea928105c5475c4013fc6d5e3a3d369292070da495f045571a2509311e7a4cb8verifiedremote.

Completed36explicitglobalatomic:6168checks,+0.2721ms interval[-0.166137,+0.710336],no reliablegain. ZIP60e94b44bcf35f4ddb6018a24427f5b42c11db4c4fd0229875da1e766bbba50everifiedremote. Completed34hoist:6808checks,+0.10845ms interval[-0.43207,+0.64898],no reliablegain.

44encodingcontrol:CPU3casespass;noGPUtest. Samepackeddescriptoras39butmode4usesoriginalcountlookups. Helpsseparateencodingfromcaching;deferredbecause39nogain. Parent39sourceunchanged. CPU38grid/byrefdeferred: grid-only=control,both=byref,byref+8instructionswithnocopy/resourceimprovementestablished.

Privatepositivecheckreuse audit:zeroone-entryANDzeroevenunlimitedper-worker-cachehitsamong430729localordinarywaitinstances/rank/17passes. Do notimplementthismemoization. Separatefanin audit at42/poll-fanin-audit.json:roughly28ms/workerlocalfanin1,45msfanin2–4,12msfanin5–16,4.7msfanin17–64,2.2msremotecategory(includeslocalguard),instrumentedconcurrentaccounting;notrecoverablewalltimeorcontentionproof.

LocalPython work/plot-env/bin/python;remote /pscratch/sd/r/rb895/team24-mpk/env/bin/python. Sourceactivate-multigpu.sh forCUDA12.9,notdefaultCUDA13. Nevereditsource/driverafterGPUlaunch. No agentsunlessuserexplicitlyasks. NoDocs/Slideschangesrequestednow. Mainstate outputs/hillclimb-active-20261125.json.

# Current continuation — November25

ACTIVE goal: a NEW repeatable speedup over validated zero-lending FIFO incumbent. No new gain yet. No attention/GEMM/math/tile changes; no agents unless explicitly requested. No Docs/Slides editing requested now.

SSH socket /tmp/team24-mpk-runtime-v14 authenticated. Do not request credentials unless access fails.

## LIVE GPU52 (retry of harness failure50)
Remote /pscratch/sd/r/rb895/team24-mpk/runs/scheduler-arguments-retry-20261125-52
Local outputs/scheduler-arguments-retry-20261125
Job61994097,nid001064,ownerPID902296,postprocessPID902297. Detached direct salloc/srun command,not idle shell. All fiveinitial processes passed800numerical/config checks;screenscomplete;selectedgridreference3;12freshpairsstarted11:52:38PST.35bareprocesses,12freshcounterbalancedpairs,2assignedSMcaptures,totalexpected5688checks. No timing verdict yet. Positive completed52requires independent allocation53using exact cachedlibraries;exclude firstnode. Keepincumbent otherwise. Neverrestartinplace on observationtimeout. One GPUallocation only.

Modes0original inline,1outlined by-value diagnostic (CPU-only;alreadyGPU42negative),2outlined constref,3outlined constref+gridconstant. Eligible namesargreference2/gridreference3. ActualCPUcalleeLDL124value,309ref,32gridref;entrySTACK896control,1264value,1416ref,864gridref. Staticcounts NOT executedcost/gain. Source17hashes agree;121taskfilesunchanged. FIFO/layout/buffers/graph/math unchanged. CPUpreflight is symlink to50preflight exactsourceidentical. Audit hashescaller+callee. Reportwriter/protocol/replicationhelpers prepared.

Failed50job61993572/nid200348 is PRESERVED,notrestarted. After three baseline gates(480checks),candidate folder reference collidedwith original FIFO compile-reference. No candidateGPUprocess ran. New52hasuniquenameargreference andprelaunchuniquenessassert. Do notmix50timingsinto52. Compactevidence/sourcefreeze/failurevalidation saved50local+remote.

## CPU-only prototype48
Remote runs/static-streams-20261125-48;localoutputs/static-streams-20261125. CorrectedCUDApreflightPID925005,3casescontrol0/stable1/directstream2. AllthreeCUDApreflightspass;resourceauditcomplete:instructions21288/21280/9192,STACK896/896/256,SHARED2288/2288/2256,REG255all;staticcountsnotgainproof. Nextsteps in NEXT-TEST.md;no48GPUprotocolyet.18sourcehasheslocal/remoteagree;Cuh/Python/newstatic_worker_stream.h changed,121taskmathfilesunchanged. No GPUtest or GPUprotocolpreparedyet. Do notlaunchwitholdgenericownershipchecker unchanged!

Worker task IDs derivedfrom row-stride instead of queues. Existing dependencyacquires/localreduceguard/NVSHMEMwaits/compute/barriers/completionincrements retained. No newGPUallocation orRuntimeConfigfield. Original108blockphysicalgridretained;eightscheduler slots return inmode2;100computeworkers unchanged. Reuseprivatecursors andunusedglobalSCproducer cursor asstop_epoch;ordinaryscheduler-eventpublicationdisabledinmode2.

Crucial control-placementreview:stable-root ordinaryrowplan matches119epochs,3,563,574tasks;but firstBEGINworker0,subsequentBEGINworker37becauseENDproducer45routes to scheduler11. Correctedprototype follows this;full17epochcontrol/task/logicalterminationreplay matchesstableFIFO. Aninitialworker0-alwaysdraft wascaughtbycode review andCPUpreflightstoppedbeforeanyGPUtest;oldpreflightretainedinpreflight-before-root-placement-review. STOPacquisitionfollowedbyROOTreacquire prevents stalefirstROOTread from skippingpublished epochs. Eachworkerfinishesitsownlocalepochbeforeadvancing/stopping; ENDalone misses1395worldordinaryancestors,notall-taskfence. Batchpreparemovesfromschedulerleadertorootworkerafteritslocalprecedingtasks,stillneedsGPUalias/numericalvalidation. Queue/loadmarkerincludesrootadmission/batchprepare,notpurequeuedwell. No speedupprediction. CPUhelper/scopes/cache/fullcontrolreplaypass;notfullGPUproof. NeedfinishCUDApreflight,auditresources,thennew numerical/tracepolicychecksandstable-rootcontrolbeforeanyGPUlaunch. Preserveparent34viaatomicreplacements.

## Completed46 — no gain
All6648checks,172libhashes,8rawSMtraces,18sourcefiles;exit0/postprocess0;graph/17passworkerassignmentmatches. Selectedspin1,noFAILEDsleep(originalSUCCESS10nssleepunchanged).12freshpairs meanbenefit−0.120758692ms,95%[-0.685535600,+0.444018215]ms. No47replication. Report/CSV/plots/sourcepatch/ZIPdone;ZIPf33e539f33f721041d537ce29318f217be8b7ec2146f61fd11bc450b7d0db3aa VERIFIEDlocallyandremotely. Keptincumbent. Do notinterpretinstrumentedpoll93.763→93.072ms/worker asrecoverablewalltime.

Completed42:6,168checks;mean−1.036865870msCI[−2.106897378,+0.033165638];no gain. ZIP635a5d84cf996a0ca4cc6d972fc05fc58c531a69d3116e3d825b4ecaf13a9274 verifiedremote.
Completed39:6,168checks;mean−0.429096858msCI[−1.535042782,+0.676849067];no gain. ZIPea928105c5475c4013fc6d5e3a3d369292070da495f045571a2509311e7a4cb8verifiedremote.
Completed36:6,168checks;+0.272100msCI[−0.166137,+0.710336];no gain. ZIP60e94b44bcf35f4ddb6018a24427f5b42c11db4c4fd0229875da1e766bbba50everifiedremote.

## Fixed workload
Qwen3-8B,TP4,fourA100,batch1,rawprompt"Explain how a GPU executes tasks. "*12,115formattedtokens,3generated,17passes,100workerCTAs/8schedulerCTAs,100LMheadpartitions,2communicationbuffers/localreduceguard,FIFOzero-lending incumbent26compile-split. Token[151667,198,32313]. 10warmups/30measured per bareprocess;maxranklocalCUDAevent perinvocation,medianperprocess;12processpairs uncertaintyunits,df11tcritical2.200985160082949. Keepallvalid observations. Do not compare absolute latencies across different nodes/GPUmemorysizes. AgreementwithtestedFIFO ononeworkload isnotindependentfullmodelproof.

Use local work/plot-env/bin/python,remote env/bin/python. Source activate-multigpu.sh for CUDA12.9 (default13conflicts). Atomicfile replacements inhardlinkclones;never editrunning GPUsource/driver. Afterpostprocess0 freeze,collectevidence,verifyexecutedsourcehashes/patch,generatefigures/report,viewfigures,buildZIP,verifyremoteSHA. Primary state outputs/hillclimb-active-20261125.json.

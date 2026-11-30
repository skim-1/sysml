"""Prepare a cached-library replication only after a positive completed study."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys
origin=Path(sys.argv[1]).resolve();target=origin.parent/'scheduler-arguments-retry-confirmation-20261125-53'
s=json.loads((origin/'holdout-summary.json').read_text())
assert s['descriptive_95pct_t_interval_ms'][0]>0,'First study did not establish a gain'
assert (origin/'exit-code.txt').read_text().strip()=='0'
assert json.loads((origin/'runtime-config-validation.json').read_text())['all_numerical_and_config_checks_pass']
assert len(json.loads((origin/'correctness-analysis.json').read_text())['rank_trials'])==json.loads((origin/'effective-plan.json').read_text())['expected_rank_trial_checks']
if not(origin/'source-sha256.json').exists():subprocess.run([sys.executable,str(origin/'freeze-evidence.py'),str(origin)],check=True)
manifest=json.loads((origin/'source-sha256.json').read_text());assert len(manifest['source'])in (17,18)
for name,digest in manifest['source'].items():assert hashlib.sha256((origin/'source'/name).read_bytes()).hexdigest()==digest
assert not target.exists(),'Existing replication must be inspected, never restarted in place'
target.mkdir();shutil.copytree(origin/'source',target/'source',copy_function=os.link,symlinks=True)
for name in ['analyze-correctness.py','check-identical-graphs.py','check-arguments.py','summarize-latency.py','cleanup-ranks.py','freeze-evidence.py','audit-resources.py']:
 shutil.copy2(origin/name,target/name)
for a,b in [('replication-driver.sh','run-study.sh'),('replication-allocation.sh','run-allocation.sh'),('replication-holdout.py','analyze-holdout.py'),('replication-completeness.py','check-completeness.py'),('experiment-plan.json','experiment-plan.json')]:shutil.copy2(origin/a,target/b)
(target/'prepared-source-sha256.json').write_text(json.dumps(dict(source=manifest['source']),indent=2)+'\n')
context=json.loads((origin/'execution-context.json').read_text());selected=json.loads((origin/'screening-selection.json').read_text())['selected'];cfg=json.loads((origin/selected/'case-config.json').read_text())
(target/'parent.json').write_text(json.dumps(dict(origin=str(origin),candidate=selected,scheduler_argument_mode=cfg['scheduler_argument_mode'],first_node=context['node'],first_allocation=context['allocation'],first_benefit_ms=s['mean_paired_benefit_ms'],first_interval_ms=s['descriptive_95pct_t_interval_ms'],source_sha256=manifest['source']),indent=2)+'\n')
(target/'launch-study.sh').write_text('''#!/bin/bash
set -eo pipefail
source /pscratch/sd/r/rb895/team24-mpk/activate-multigpu.sh >/dev/null 2>&1
if squeue -u rb895 -h -o '%j' | grep -q '^team24-';then echo 'A Team24 allocation is still active';exit 1;fi
exec salloc -A m4999_g -C gpu -q interactive -N 1 --gpus=4 --cpus-per-task=128 -t 01:00:00 --exclude='''+context['node']+''' -J team24-metadata-confirm srun -N 1 -n 1 --gpus=4 --cpus-per-task=128 bash '''+str(target/'run-allocation.sh')+'\n')
print('PREPARED_REPLICATION',target,'candidate',selected,'exclude',context['node'])

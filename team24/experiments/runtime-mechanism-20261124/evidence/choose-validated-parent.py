"""Accept a new incumbent only using the independent paired confirmation."""
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);s=json.loads((p/'holdout-summary.json').read_text())
assert json.loads((p/'completeness-validation.json').read_text())['planned_bare_and_nsight_runs_completed']
assert json.loads((p/'runtime-config-validation.json').read_text())['all_numerical_and_config_checks_pass']
old=p.parent/'fifo-identity-20261123-26/compile-split/compiled'
result=dict(compiled=str(old),cap=16,entry=0,kind='zero',accepted_new_incumbent=False,
    rule='Require positive lower end of independent paired 95% interval',confirmation=s)
if s['descriptive_95pct_t_interval_ms'][0]>0:
    selected=(p/'selected-name.txt').read_text().strip();cfg=json.loads((p/selected/'case-config.json').read_text())
    result.update(compiled=str(p/selected/'compiled'),cap=cfg['prefetch_cap'],entry=cfg['static_entry'],accepted_new_incumbent=True)
(p/'validated-parent.json').write_text(json.dumps(result,indent=2)+'\n')
print('Validated parent:',result['compiled'],'new incumbent:',result['accepted_new_incumbent'])

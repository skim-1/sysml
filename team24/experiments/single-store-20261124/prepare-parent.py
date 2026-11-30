from pathlib import Path
import json,sys
p=Path(sys.argv[1]);prior=p.parent/'ring-index-20261124-32'
s=json.loads((prior/'holdout-summary.json').read_text());assert (prior/'exit-code.txt').read_text().strip()=='0'
assert json.loads((prior/'runtime-config-validation.json').read_text())['all_numerical_and_config_checks_pass']
accepted=s['descriptive_95pct_t_interval_ms'][0]>0
if accepted:
 mask=int((prior/'selected-config.txt').read_text().split()[1]);library=prior/s['selected']/'compiled';profile=prior/'profile-candidate/compiled'
else:
 mask=0;library=p.parent/'fifo-identity-20261123-26/compile-split/compiled';profile=p.parent/'zero-split-confirmation-20261123-28/profile-candidate/compiled'
assert library.is_dir() and profile.is_dir()
(p/'parent-config.txt').write_text(f'{mask} {library} {profile}\n')
(p/'parent.json').write_text(json.dumps(dict(prior_study_accepted=accepted,parent_mask=mask,library=str(library),profile_library=str(profile),selection_rule='Completed prior paired lower 95% interval must exceed zero; median alone cannot promote'),indent=2)+'\n')

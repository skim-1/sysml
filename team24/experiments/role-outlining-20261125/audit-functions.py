from pathlib import Path
import json,sys
p=Path(sys.argv[1]);rows=[]
for name,mask in [('control',0),('lender',1),('scheduler',2),('both',3),('previous-static-entry',0)]:
 lines=(p/'preflight'/name/'resources.txt').read_text().splitlines();functions=[x for x in lines if 'Function' in x]
 lender=any('execute_lending_scheduler' in x for x in functions);scheduler=any('execute_scheduler' in x for x in functions)
 assert lender==bool(mask&1),(name,lender)
 assert scheduler==bool(mask&2),(name,scheduler)
 resources=next(lines[i+1].strip() for i,x in enumerate(lines[:-1]) if 'persistent_kernel' in x)
 rows.append(dict(case=name,mask=mask,lender_out_of_line=lender,scheduler_out_of_line=scheduler,persistent_entry_resources=resources))
(p/'outlined-function-validation.json').write_text(json.dumps(dict(rows=rows,limits='Separate function symbols prove code organization, not executed-work reduction, instruction-cache behavior or speedup.'),indent=2)+'\n');print('PASS: CUDA resource tables verify intended separate role functions')

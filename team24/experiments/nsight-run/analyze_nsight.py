import csv, io, json
from pathlib import Path
p=Path(__file__).resolve().parent
text=(p/'kernel-trace-output.txt').read_text()
rows=list(csv.DictReader(io.StringIO(text[text.index('Start (ns),'):].strip())))
k={r['Name'].split('(')[0]:{'start_ns':int(r['Start (ns)']),'duration_ns':int(r['Duration (ns)']),'stream':int(r['Strm']),'blocks':int(r['GrdX'])} for r in rows}
for r in k.values(): r['end_ns']=r['start_ns']+r['duration_ns']
w,s=k['worker_kernel'],k['scheduler_kernel']
result={'kernels':k,'kernel_span_ns':max(r['end_ns'] for r in k.values())-min(r['start_ns'] for r in k.values()),'summed_kernel_duration_ns':sum(r['duration_ns'] for r in k.values()),'worker_scheduler_overlap_ns':max(0,min(w['end_ns'],s['end_ns'])-max(w['start_ns'],s['start_ns'])),'scheduler_start_after_worker_ns':s['start_ns']-w['start_ns'],'worker_end_after_scheduler_ns':w['end_ns']-s['end_ns'],'interpretation':'Overlapping kernel lifetimes are not a scheduler overhead breakdown.'}
(p/'analysis_summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))

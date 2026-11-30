"""Package reports and compact evidence; omit weights and huge raw traces."""
from pathlib import Path
import zipfile

p = Path(__file__).resolve().parent
project = p.parents[1]
names = ['scheduler-hillclimb-20261122', 'queue-publication-20261122',
         'scheduler-confirmation-20261122', 'polling-hillclimb-20261122',
         'polling-fifo-confirmation-20261122', 'local-scope-confirmation-20261122',
         'worker-capacity-20261122', 'worker-capacity-confirmation-20261123',
         'worker-capacity-validation-20261123']
archive = p / 'evidence-bundle.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as out:
    out.writestr('START_HERE.txt',
        'Open outputs/worker-capacity-validation-20261123/README.md for the final result.\n'
        'The earlier incomplete validation is excluded.\n'
        'Compact archives contain raw trial records and logs. Full native profiler traces,\n'
        'compiled kernels and tensor binaries remain at the documented Perlmutter paths.\n')
    for name in names:
        folder = project / 'outputs' / name
        for f in sorted(folder.iterdir()):
            if not f.is_file() or f == archive: continue
            small = f.suffix in ['.md', '.json', '.csv', '.py', '.sh', '.tsv', '.txt', '.patch', '.png', '.pdf', '.log']
            compressed = f.name in ['compact-evidence.tar.gz', 'executed-source-overlay.tar.gz', 'before-head-partitions.tar.gz']
            if (small or compressed) and f.stat().st_size < 15_000_000:
                out.write(f, str(f.relative_to(project)))
    for rel in ['work/mirage/demo/qwen3/demo.py', 'work/mirage/python/mirage/mpk/persistent_kernel.py',
                'work/mirage/tests/check_fixed_head_partitions.py']:
        out.write(project / rel, rel)
print('Saved', archive, 'bytes', archive.stat().st_size)

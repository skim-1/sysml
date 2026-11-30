"""Inspect actual backward polling loops and the unchanged 64-bit control."""
from pathlib import Path
import json
import re
import subprocess
import sys

p = Path(sys.argv[1])
tool = '/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/bin/cuobjdump'

def stream(library):
    raw = subprocess.check_output([tool, '--dump-sass', str(library)], text=True)
    active = False
    instructions = []
    addresses = []
    for line in raw.splitlines():
        if 'Function :' in line:
            active = 'persistent_kernel' in line
        if not active:
            continue
        m = re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s*(.*?)\s*/\* 0x', line)
        if m:
            addresses.append(int(m[1], 16))
            instructions.append(re.sub(r'\s+', ' ', m[2]).strip())
    assert instructions
    return addresses, instructions

parent = p.parent / 'trigger-metadata-20261125-34'
_, old = stream(parent / 'preflight/control/preflight.so')
_, control = stream(p / 'preflight/control/preflight.so')
assert len(old) == len(control)
differences = [dict(index=i, old=a, new=b)
               for i, (a, b) in enumerate(zip(old, control)) if a != b]
a = (parent / 'source/include/mirage/persistent_kernel/persistent_kernel.cuh').read_text().splitlines()
b = (p / 'source/include/mirage/persistent_kernel/persistent_kernel.cuh').read_text().splitlines()
for r in differences:
    for k in ('old', 'new'):
        assert re.fullmatch(r'IMAD.MOV.U32 R8, RZ, RZ, 0x[0-9a-f]+ ;', r[k]), r
    x = int(re.search(r'0x([0-9a-f]+)', r['old'])[1], 16)
    y = int(re.search(r'0x([0-9a-f]+)', r['new'])[1], 16)
    assert a[x-1].strip() == b[y-1].strip(), (x, y)
    r['assertion'] = a[x-1].strip()
(p / 'control-stream-differences.json').write_text(json.dumps(dict(
    instruction_count=len(control), differences=differences,
    all_other_normalized_instructions_identical=True,
    assertion_source_lines_identical=True), indent=2) + '\n')

results = []
for name, expected in [('control', 0), ('ordinary', 2), ('both', 4)]:
    addresses, instructions = stream(p / f'preflight/{name}/preflight.so')
    by_address = {address: i for i, address in enumerate(addresses)}
    loops = []
    for i, text in enumerate(instructions):
        match = re.search(r'\bBRA(?:\.U)? 0x([0-9a-f]+)', text)
        if not match:
            continue
        target = int(match[1], 16)
        if target not in by_address or target > addresses[i]:
            continue
        start = by_address[target]
        body = instructions[start:i+1]
        if not any('LD.E.64.STRONG.SYS' in x for x in body):
            continue
        if any('CCTL' in x for x in body):
            continue
        loops.append(dict(start_address=hex(target), end_address=hex(addresses[i]),
                          loop=body, surrounding_instructions=[
                              dict(address=hex(addresses[j]), instruction=instructions[j])
                              for j in range(max(0, start-14), min(len(instructions), i+20))]))
    assert len(loops) == expected, (name, len(loops), expected)
    results.append(dict(case=name, relaxed_poll_loops_without_cache_control=len(loops), loops=loops))
(p / 'generated-loop-validation.json').write_text(json.dumps(dict(
    rows=results,
    limits='Static control-flow inspection. These loops omit CCTL; the surrounding acquire confirmation must also be reviewed. Not an executed-cost or speedup measurement.'), indent=2) + '\n')
print('PASS: default control differs only in', len(differences), 'assertion-line constants')
print('PASS: distinct relaxed poll loops', [(r['case'], len(r['loops'])) for r in results])

"""Keep the existing head task graph fixed while varying runtime worker capacity.

No attention/GEMM implementation changes. Explicit override supports greedy,
non-speculative decoding. Default retains the original worker-dependent tiling.
"""
from pathlib import Path
import os
import sys

root = Path(sys.argv[1])
changes = {}

def one(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new, 1)

p = root / 'demo/qwen3/demo.py'
s = p.read_text()
s = one(s, '    parser.add_argument("--load-compiled", default=None,',
'''    parser.add_argument("--lm-head-partitions", type=int, default=None,
                        help="Keep greedy LM-head/argmax tiling fixed while varying runtime workers")
    parser.add_argument("--load-compiled", default=None,''')
s = one(s, '''        if vocab_size % num_workers or (vocab_size // num_workers) % 64:
            raise ValueError("LM-head output tiles must be divisible by 64; choose compatible workers")''',
'''        lm_head_partitions = args.lm_head_partitions if args.lm_head_partitions is not None else num_workers
        if args.lm_head_partitions is not None and (args.do_sample or args.spec_decode):
            raise ValueError("Fixed head partitions currently support greedy non-speculative decoding")
        if lm_head_partitions < 1 or vocab_size % lm_head_partitions or (vocab_size // lm_head_partitions) % 64:
            raise ValueError("Choose positive compatible LM-head partitions")
        if args.lm_head_partitions is not None and (vocab_size // lm_head_partitions) % 128:
            raise ValueError("Explicit LM-head partitions require aligned 128-column tiles")
        os.environ["MPK_LM_HEAD_PARTITIONS"] = str(lm_head_partitions)''')
assert 'mpk.num_workers' in s
# These uses are exclusively head partial buffers, head grids, and sampling
# partial buffers. Sampling cannot use the explicit override in this experiment.
s = s.replace('mpk.num_workers', 'lm_head_partitions')
s = one(s, '                "num_workers": num_workers,',
'''                "num_workers": num_workers,
                "lm_head_partitions": lm_head_partitions,''')
changes[p] = s
p = root / 'python/mirage/mpk/persistent_kernel.py'
s = p.read_text()
s = one(s, '            "num_workers": self.num_workers,',
'''            "num_workers": self.num_workers,
            "lm_head_partitions": int(os.environ.get("MPK_LM_HEAD_PARTITIONS", str(self.num_workers))),''')
s = one(s, '        errors = []\n', '''        errors = []
        if "MPK_LM_HEAD_PARTITIONS" in os.environ:
            requested_parts = int(os.environ["MPK_LM_HEAD_PARTITIONS"])
            if saved.get("lm_head_partitions", saved.get("num_workers")) != requested_parts:
                errors.append("lm_head_partitions: compiled head task graph mismatch")
''')
changes[p] = s
for p, content in changes.items():
    temporary = p.with_name(p.name + '.fixed-head-tmp')
    temporary.write_text(content)
    os.replace(temporary, p)
print('Head partition count decoupled from runtime worker count:', root)

import pathlib,os
src=pathlib.Path(os.environ['PSCRATCH'])/'team24-mpk/runs/multigpu-20261108-01/source'
p=src/'demo/qwen3/demo.py';s=p.read_text();old='    # 96 and 64 are enough to cover all Qwen3 model? Please update the method\n';new='    # CUTLASS requires at least 64 output columns for this Ampere tile.\n    # Tensor parallelism can shrink QKV to 1536 columns: 96 tasks would\n    # incorrectly request a 16-column tile. Keep valid 64-column tiles.\n    if use_cutlass_kernel and size < 96 * 64 and size % 64 == 0:\n        return size // 64\n'+old
assert old in s;p.write_text(s.replace(old,new))
p=src/'include/mirage/persistent_kernel/persistent_kernel.cuh';s=p.read_text()
for phase in ['START','END']:
 old=f'      SM_W_{phase}(8 + task_desc->task_type - 101);\n    }}'
 new=f'      SM_W_{phase}(8 + task_desc->task_type - 101);\n    }} else if (task_desc->task_type == TASK_NVSHMEM_ALLGATHER_STRIDED_PUT ||\n               task_desc->task_type == TASK_NVSHMEM_TILE_ALLREDUCE) {{\n      SM_W_{phase}(31);\n    }}'
 assert old in s;s=s.replace(old,new)
p.write_text(s)
p=src/'demo/qwen3/assigned_sm_adapter.py';s=p.read_text();s=s.replace("TASKS=['EMBEDDING'", "NAMES[31]='communication_task'\nTASKS=['EMBEDDING'");p.write_text(s)
print('Fixed invalid sharded QKV GEMM tile and added communication task marker 31')

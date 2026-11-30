"""Check observed role transitions/task cursors, independently of token matching."""
from pathlib import Path
import json
import sys

root = Path(sys.argv[1]); rows = []
for folder in sorted(root.iterdir()):
    if not folder.is_dir() or not (folder / 'output.json').exists(): continue
    cfg = json.loads((folder / 'case-config.json').read_text())
    if cfg['policy'] != 'dynamic_state': continue
    workers, loans = cfg['workers'], cfg['loans']
    chunks=cfg.get("lending_chunk_rows",0)
    for rank in range(4):
        graph = json.loads((folder / 'compiled' / f'task_graph_rank{rank}.json').read_text())
        # Borrowed workers occupy the tail; on these graphs they all receive
        # a complete, equal-length row per epoch, with no control/partial row.
        per_epoch, remainder = divmod(len(graph['all_tasks'])-2, workers)
        phase_count=1 if not chunks else (per_epoch+bool(remainder)+chunks-1)//chunks
        assert remainder <= workers-loans
        records = json.loads((folder / f'rank{rank}.trials.json').read_text())['trials']
        for trial in records:
            stats = trial['runtime_stats']['dynamic_worker_role_and_task_counts']
            assert len(stats) == workers*2
            assert all(x == 0 for x in stats[:2*(workers-loans)])
            for worker in range(workers-loans, workers):
                assert stats[2*worker] == 17*phase_count, (folder.name, rank, trial['trial'], worker, stats[2*worker])
                assert stats[2*worker+1] == 17*per_epoch
            rows.append(dict(case=folder.name, rank=rank, trial=trial['trial'],
                             borrowed_workers=loans, transitions_per_borrowed_worker=17*phase_count,
                             claimed_tasks_per_borrowed_worker=17*per_epoch))
assert rows
(root / 'lending-stats-validation.json').write_text(json.dumps(dict(
    checked_dynamic_rank_trials=len(rows), all_transition_and_cursor_checks_passed=True,
    rank_trials=rows), indent=2)+'\n')
print('PASS:', len(rows), 'dynamic rank/trial role and exact borrowed-task-count checks.')

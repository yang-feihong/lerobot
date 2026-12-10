import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def invoke(program, *, distributed):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    for key in ["WORLD_SIZE", "LOCAL_RANK", "RANK"]:
        env.pop(key, None)
    if distributed:
        env.update(WORLD_SIZE="2", LOCAL_RANK="1", RANK="1")
    return subprocess.run(
        [sys.executable, "-c", program], env=env, capture_output=True, text=True, timeout=5
    )


def test_failed_rank_does_not_wait_for_blocking_finalizer(tmp_path):
    marker = tmp_path / "finalizer"
    program = f'''import atexit,time
from pathlib import Path
from lerobot.common.distributed_failure import run_training_cli
def finalizer():
 Path({str(marker)!r}).write_text('entered')
 time.sleep(60)
atexit.register(finalizer)
def fail(): raise ValueError('Every MEM-ViT sample must have at least one valid frame.')
run_training_cli(fail)
'''
    start = time.monotonic()
    result = invoke(program, distributed=True)
    assert result.returncode == 1
    assert "TRAIN_WORKER_FATAL" in result.stderr
    assert "ValueError: Every MEM-ViT" in result.stderr
    assert time.monotonic() - start < 5
    assert not marker.exists()


def test_single_process_preserves_normal_exception_cleanup(tmp_path):
    marker = tmp_path / "finalizer"
    program = f'''import atexit
from pathlib import Path
from lerobot.common.distributed_failure import run_training_cli
atexit.register(lambda: Path({str(marker)!r}).write_text('cleaned'))
def fail(): raise ValueError('original failure')
run_training_cli(fail)
'''
    result = invoke(program, distributed=False)
    assert result.returncode == 1
    assert "original failure" in result.stderr
    assert "TRAIN_WORKER_FATAL" not in result.stderr
    assert marker.read_text() == "cleaned"


def test_success_does_not_bypass_normal_cleanup(tmp_path):
    marker = tmp_path / "finalizer"
    program = f'''import atexit
from pathlib import Path
from lerobot.common.distributed_failure import run_training_cli
atexit.register(lambda: Path({str(marker)!r}).write_text('cleaned'))
assert run_training_cli(lambda:42)==42
'''
    result = invoke(program, distributed=True)
    assert result.returncode == 0
    assert marker.read_text() == "cleaned"


def test_keyboard_interrupt_keeps_interrupt_semantics():
    result = invoke('''from lerobot.common.distributed_failure import run_training_cli
def fail(): raise KeyboardInterrupt()
run_training_cli(fail)
''', distributed=True)
    assert "KeyboardInterrupt" in result.stderr
    assert "TRAIN_WORKER_FATAL" not in result.stderr


def test_fatal_worker_preserves_committed_sqlite_journal(tmp_path):
    database = tmp_path / "journal.sqlite3"
    program = f'''import sqlite3
from lerobot.common.distributed_failure import run_training_cli
connection=sqlite3.connect({str(database)!r})
connection.execute('pragma journal_mode=WAL')
connection.execute('create table events(step integer)')
connection.execute('insert into events values (250)')
connection.commit()
def fail(): raise RuntimeError('failed rank')
run_training_cli(fail)
'''
    result = invoke(program, distributed=True)
    assert result.returncode == 1
    import sqlite3

    with sqlite3.connect(database) as connection:
        assert connection.execute("select step from events").fetchall() == [(250,)]


def test_explicit_exit_keeps_cli_exit_code():
    result = invoke('''from lerobot.common.distributed_failure import run_training_cli
def fail(): raise SystemExit(2)
run_training_cli(fail)
''', distributed=True)
    assert result.returncode == 2
    assert "TRAIN_WORKER_FATAL" not in result.stderr

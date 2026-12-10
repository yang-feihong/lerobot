import json
import os
from pathlib import Path
import subprocess
import sys


def invoke(program):
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(root/'src'), WORLD_SIZE='2', LOCAL_RANK='0', RANK='0')
    return subprocess.run([sys.executable,'-c',program], env=env, capture_output=True, text=True, timeout=5)


def test_fatal_diagnostics_survive_worker_exit(tmp_path):
    result = invoke(f'''from lerobot.common.training_flight_recorder import TrainingFlightRecorder
from lerobot.common.distributed_failure import run_training_cli
r=TrainingFlightRecorder({str(tmp_path)!r},0)
r.begin(250,1)
r.stage('backward')
def fail(): raise ValueError('recompute failure')
run_training_cli(fail)
''')
    assert result.returncode == 1
    failure = json.loads((tmp_path/'failure_diagnostics/rank0/failure.json').read_text())
    assert failure['optimizer_step'] == 250
    assert failure['phase'] == 'backward'
    assert 'ValueError: recompute failure' in failure['traceback']


def test_broken_output_pipe_still_exits_without_finalizers():
    result = invoke('''import atexit,sys,time
from lerobot.common.distributed_failure import run_training_cli
atexit.register(lambda:time.sleep(60))
class Broken:
 def flush(self): raise BrokenPipeError('closed log pipe')
sys.stdout=Broken()
def fail(): raise ValueError('original failure')
run_training_cli(fail)
''')
    assert result.returncode == 1
    assert 'original failure' in result.stderr

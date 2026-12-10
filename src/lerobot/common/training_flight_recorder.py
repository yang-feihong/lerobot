"""Bounded per-rank breadcrumbs, written before risky CUDA computations."""
import json
import os
import subprocess
import sys
import time
import traceback
from contextvars import ContextVar
from pathlib import Path

_active = ContextVar('training_flight_recorder', default=None)


def _plain(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool, list, tuple)) or value is None:
        return value
    return repr(value)


class TrainingFlightRecorder:
    def __init__(self, run_dir, rank, *, slots=8):
        self.root = Path(run_dir) / 'failure_diagnostics' / ('rank' + str(rank))
        self.root.mkdir(parents=True, exist_ok=True)
        self.rank, self.slots, self.sequence = rank, slots, -1
        self.current = {'rank': rank, 'pid': os.getpid(), 'phase': 'initializing'}
        _active.set(self)

    def _write(self, name, payload):
        path = self.root / name
        temporary = path.with_suffix(path.suffix + '.tmp')
        with temporary.open('w') as stream:
            json.dump(payload, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)

    def begin(self, step, accumulation):
        self.sequence += 1
        self.current = dict(rank=self.rank, pid=os.getpid(), optimizer_step=step,
                            accumulation=accumulation, sequence=self.sequence, phase='data_load')
        self.stage('data_load')

    def batch(self, batch):
        keys = {'index', 'episode_index', 'frame_index', 'timestamp', 'task_index',
                'task', 'semantic_view_name', 'loss_semantic_id', 'action_ee_delta_is_valid',
                'observation.state_history_time_offsets'}
        self.current['batch'] = {key: _plain(value) for key,value in batch.items()
                                 if key in keys or key.endswith('_is_pad')}
        self.current['shapes'] = {key:list(value.shape) for key,value in batch.items()
                                  if hasattr(value, 'shape')}
        # Save only small RNG state, never images/model/optimizer payloads.
        import torch
        state = {'cpu': torch.get_rng_state(), 'sequence': self.sequence}
        if torch.cuda.is_available():
            state['cuda'] = torch.cuda.get_rng_state()
        path = self.root / f'rng{self.sequence % self.slots}.pt'
        torch.save(state, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        self.current['rng_file'] = path.name
        self.stage('prepared')

    def stage(self, phase, **details):
        self.current.update(phase=phase, time=time.time(), **details)
        self._write(f'batch{max(self.sequence,0) % self.slots}.json', self.current)

    def failure(self, error):
        # Never inspect CUDA tensors here: a poisoned device may block forever.
        payload = dict(self.current, exception=type(error).__name__, message=str(error),
                       traceback=''.join(traceback.format_exception(error)))
        self._write('failure.json', payload)
        # A separate CPU process queries the driver. Never wait for a wedged
        # nvidia-smi from the failed training rank or its recovery supervisor.
        subprocess.Popen([sys.executable, '-m', __name__, '--gpu-status', str(self.root)],
                         start_new_session=True, close_fds=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def record_training_stage(phase, **details):
    recorder = _active.get()
    if recorder is not None:
        recorder.stage(phase, **details)


def record_memory_windows(**windows):
    recorder = _active.get()
    if recorder is not None:
        values = dict(recorder.current.get('windows', {}))
        values.update({k:_plain(v) for k,v in windows.items() if v is not None})
        recorder.stage('memory_plan', windows=values)


def record_training_failure(error):
    recorder = _active.get()
    if recorder is not None:
        recorder.failure(error)


def collect_driver_status(root):
    root = Path(root)
    result = {'time': time.time()}
    try:
        with (root / 'nvidia-smi.txt').open('w') as stream:
            process = subprocess.Popen(['nvidia-smi', '-q'], stdout=stream, stderr=subprocess.STDOUT)
            result['pid'] = process.pid
            try:
                result['exit_code'] = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                result['timeout_seconds'] = 10
                # Do not wait again: a driver syscall may be uninterruptible.
    except Exception as error:
        result['error'] = repr(error)
    (root / 'driver_query.json').write_text(json.dumps(result))


if __name__ == '__main__' and len(sys.argv) == 3 and sys.argv[1] == '--gpu-status':
    collect_driver_status(sys.argv[2])

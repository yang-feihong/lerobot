import json
import sys
from types import SimpleNamespace

import pytest
import lerobot.common.training_flight_recorder as module


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    token = module._active.set(None)
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *args, **kwargs: None)
    yield
    module._active.reset(token)


def test_bounded_breadcrumbs_and_complete_exception(tmp_path):
    recorder = module.TrainingFlightRecorder(tmp_path, 7, slots=3)
    for step in range(10):
        recorder.begin(step, 2)
        module.record_training_stage('backward')
    try:
        raise ValueError('Every MEM-ViT sample must have at least one valid frame.')
    except ValueError as error:
        module.record_training_failure(error)
    files = list(recorder.root.glob('batch*.json'))
    assert len(files) == 3
    failure = json.loads((recorder.root/'failure.json').read_text())
    assert failure['rank'] == 7
    assert failure['optimizer_step'] == 9
    assert failure['accumulation'] == 2
    assert failure['phase'] == 'backward'
    assert 'ValueError: Every MEM-ViT' in failure['traceback']


def test_failure_never_queries_cuda(tmp_path, monkeypatch):
    class PoisonedCuda:
        def __getattr__(self, name):
            raise AssertionError('must not inspect CUDA during failure')
    monkeypatch.setitem(sys.modules, 'torch', PoisonedCuda())
    recorder = module.TrainingFlightRecorder(tmp_path, 0)
    recorder.begin(250, 0)
    module.record_training_failure(RuntimeError('illegal instruction'))
    assert (recorder.root/'failure.json').exists()


def test_batch_metadata_does_not_store_images(tmp_path, monkeypatch):
    class Tensor:
        shape = (2,)
        def detach(self): return self
        def cpu(self): return self
        def tolist(self): return [348,934]
    fake = SimpleNamespace(get_rng_state=lambda:b'rng', cuda=SimpleNamespace(is_available=lambda:False),
                           save=lambda state,path:path.write_bytes(b'rng'))
    monkeypatch.setitem(sys.modules, 'torch', fake)
    recorder = module.TrainingFlightRecorder(tmp_path, 1)
    recorder.begin(250, 0)
    recorder.batch({'episode_index':Tensor(), 'observation.images.base_0_rgb':Tensor(),
                    'observation.state_is_pad':Tensor()})
    module.record_memory_windows(image=Tensor())
    record = json.loads((recorder.root/'batch0.json').read_text())
    assert record['batch']['episode_index'] == [348,934]
    assert 'observation.images.base_0_rgb' not in record['batch']
    assert record['windows']['image'] == [348,934]
    assert (recorder.root/'rng0.pt').read_bytes() == b'rng'


def test_no_recorder_is_noop():
    module.record_training_stage('forward')
    module.record_memory_windows(image=object())
    module.record_training_failure(RuntimeError('test'))


def test_driver_query_timeout_does_not_wait_again(tmp_path, monkeypatch):
    class Process:
        pid = 123
        calls = 0
        killed = False
        def wait(self, timeout):
            self.calls += 1
            raise module.subprocess.TimeoutExpired('nvidia-smi', timeout)
        def kill(self): self.killed = True
    process = Process()
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *args,**kwargs:process)
    module.collect_driver_status(tmp_path)
    assert process.calls == 1 and process.killed
    assert json.loads((tmp_path/'driver_query.json').read_text())['timeout_seconds'] == 10

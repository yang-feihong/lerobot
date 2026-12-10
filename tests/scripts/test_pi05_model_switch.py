from pathlib import Path
from threading import Lock, get_ident
from types import SimpleNamespace

import pytest

from lerobot.scripts import pi05_vla_server as api


def fake_engine(monkeypatch):
    made = []
    class Engine:
        def __init__(self, args, *, base_state_cache, worker_executor):
            if args.policy_path == 'bad':
                raise ValueError('invalid architecture')
            self.policy_path = Path(args.policy_path)
            self.chunk_scheduling_mode = 'SYNC'
            self.stop_on_model_task_complete = False
            self.cache, self.executor = base_state_cache, worker_executor
            self._request_gate, self._model_lock = Lock(), Lock()
            self._worker = SimpleNamespace(is_alive=lambda:False)
            self._input_pipeline = SimpleNamespace(thread=SimpleNamespace(is_alive=lambda:False))
            self.cache.reused_bytes = 1024 if made else 0
            self.stopped = False
            made.append(self)
        def start(self):
            self.thread_id = self.executor.submit(get_ident).result()
        def stop(self):
            self.stopped = True
        def hot_swap_checkpoint(self, value):
            return dict(accepted=str(value)==str(self.policy_path),load_strategy='hot_swap')
        def health(self):
            return dict(ok=not self.stopped)
        def input_spec(self):
            return {'model':str(self.policy_path)}
    monkeypatch.setattr(api, 'AsyncRTCPolicy', Engine)
    monkeypatch.setattr(api, '_resolve_policy_path', Path)
    monkeypatch.setattr(api.torch._dynamo, 'reset', lambda:None)
    return made


def test_cold_switch_retains_thread_cache_and_stable_endpoint(monkeypatch):
    made = fake_engine(monkeypatch)
    engine = api.SwitchablePolicy(SimpleNamespace(policy_path='a'))
    engine.start()
    try:
        result = engine.hot_swap_checkpoint('b')
        assert result['load_strategy'] == 'base_reuse_reload'
        assert result['reused_base_bytes'] == 1024
        assert made[0].stopped
        assert made[0].thread_id == made[1].thread_id
        assert made[0].cache is made[1].cache
        assert engine.input_spec() == {'model':'b'}
        assert engine.hot_swap_checkpoint('b')['load_strategy'] == 'hot_swap'
        assert len(made)==2
    finally:
        engine.stop()


def test_failed_rebuild_does_not_expose_old_model_as_ready(monkeypatch):
    made = fake_engine(monkeypatch)
    engine = api.SwitchablePolicy(SimpleNamespace(policy_path='a'))
    engine.start()
    try:
        with pytest.raises(ValueError,match='invalid architecture'):
            engine.hot_swap_checkpoint('bad')
        assert made[0].stopped
        assert not engine.health()['ok']
        with pytest.raises(api.InferenceBusyError):
            engine.input_spec()
    finally:
        engine.stop()


@pytest.mark.parametrize('method',['submit','infer_request'])
def test_stopped_engine_rejects_new_inference(method):
    from threading import Event
    engine = api.AsyncRTCPolicy.__new__(api.AsyncRTCPolicy)
    engine._stop = Event()
    engine._stop.set()
    engine._request_gate, engine._model_lock = Lock(), Lock()
    with pytest.raises(api.InferenceBusyError,match='stopped or switching'):
        getattr(engine,method)(SimpleNamespace())

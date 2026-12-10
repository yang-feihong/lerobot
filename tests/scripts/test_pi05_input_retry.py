import threading
from types import SimpleNamespace
from unittest.mock import Mock

from lerobot.scripts.pi05_ready_input import LatestReadyInput
from lerobot.scripts.pi05_vla_server import AsyncRTCPolicy
from lerobot.scripts.pi05_ready_input import ReadyInput


def test_retry_cannot_overwrite_newer_input_or_cross_epoch():
    pipe = LatestReadyInput(lambda p:p)
    pipe.start()
    try:
        pipe.submit('first'); first=pipe.take(timeout=2)
        assert first is not None
        pipe.submit('newer')
        assert not pipe.retry(first)
        newer=pipe.take(timeout=2)
        assert newer.packet=='newer'
        assert pipe.retry(newer)
        again=pipe.take(timeout=2)
        assert again.packet=='newer'
        pipe.reset()
        assert not pipe.retry(again)
    finally:
        pipe.close()
    assert not pipe.retry(first)


def test_sync_worker_recovers_after_one_transient_failure_without_new_observation():
    from test_engine_output_pipeline import engine,packet,wait_record
    p=engine();attempts=[];predict=p.policy.predict_action_chunk_in_eval
    def transient(batch,**kwargs):
        attempts.append(1)
        if len(attempts)==1:raise RuntimeError('transient')
        return predict(batch,**kwargs)
    p.policy.predict_action_chunk_in_eval=transient
    try:
        p.submit(packet(1));wait_record(p,1)
        assert len(attempts)==2 and len(p.calls)==1
    finally:p.stop()


def test_post_inference_recording_failure_does_not_repeat_model_call():
    import pytest
    from test_engine_output_pipeline import engine,packet
    from lerobot.scripts.pi05_result_pipeline import AsyncRecorder
    class FailedDisk:
        root='/unused-failed-recorder'
        def event(self,*args,**kwargs):pass
        def observation(self,*args):pass
        def action(self,value):raise OSError('recording failed after inference')
    p=engine(recorder=AsyncRecorder(FailedDisk()))
    try:
        p.submit(packet(1));assert p._stop.wait(2)
        assert len(p.calls)==1 and 'recording failed' in p._last_error_traceback
    finally:
        with pytest.raises(RuntimeError):p.stop()

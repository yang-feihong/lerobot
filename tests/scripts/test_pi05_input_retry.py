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
    stop=threading.Event()
    packet=SimpleNamespace(control_epoch=7,sim_step=0)
    pipe=LatestReadyInput(lambda p:p)
    pipe.start()
    attempts=[];published=[]
    def infer(p,prepared):
        attempts.append(p)
        if len(attempts)==1:
            raise RuntimeError('transient')
        return SimpleNamespace(sequence=1,source_step=0,inference_seconds=.01,
            inference_delay_steps=0,processed=SimpleNamespace(shape=(50,13)))
    def publish(record):
        published.append(record)
        stop.set()
    engine=SimpleNamespace(_stop=stop,_warmup_requested=threading.Event(),
        _input_pipeline=pipe,_model_lock=threading.Lock(),_control_epoch=7,
        _infer_unlocked=infer,_publish_record=publish,
        recorder=SimpleNamespace(event=Mock()))
    pipe.submit(packet)
    thread=threading.Thread(target=AsyncRTCPolicy._run_loop,args=(engine,))
    thread.start();thread.join(timeout=4)
    try:
        assert not thread.is_alive()
        assert len(attempts)==2
        assert len(published)==1
    finally:
        stop.set();pipe.close();thread.join(timeout=2)


def test_post_inference_recording_failure_does_not_repeat_model_call():
    stop=threading.Event()
    packet=SimpleNamespace(control_epoch=7,sim_step=0)
    pending=[ReadyInput(0,1,packet,None,1,2)]
    def take(timeout=.25):
        if pending:
            return pending.pop()
        if timeout:
            stop.set()
        return None
    retry=Mock()
    infer=Mock(return_value=SimpleNamespace())
    engine=SimpleNamespace(_stop=stop,_warmup_requested=threading.Event(),
        _input_pipeline=SimpleNamespace(take=take,is_current=lambda p:True,retry=retry),
        _model_lock=threading.Lock(),_control_epoch=7,_infer_unlocked=infer,
        _publish_record=Mock(side_effect=OSError('recording failed after inference')),
        recorder=SimpleNamespace(event=Mock()))
    AsyncRTCPolicy._run_loop(engine)
    infer.assert_called_once()
    retry.assert_not_called()

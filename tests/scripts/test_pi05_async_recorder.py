from threading import Event, current_thread
import time
from types import SimpleNamespace

import pytest
from lerobot.scripts.pi05_result_pipeline import AsyncRecorder


def test_slow_recorder_keeps_submission_time_and_never_writes_on_model_thread():
    entered, release = Event(), Event()
    records = []

    class Disk:
        root = "/unused"

        def event(self, kind, **kwargs):
            assert current_thread().name == "model-recording"
            entered.set()
            assert release.wait(2)
            records.append(kwargs)

    recorder = AsyncRecorder(Disk())
    recorder.start()
    try:
        before = time.monotonic_ns()
        recorder.event("a")
        after = time.monotonic_ns()
        assert entered.wait(1)
        release.set()
        recorder.worker.drain()
        assert before <= records[0]["monotonic_ns"] <= after
    finally:
        release.set()
        recorder.close()


def test_recording_overload_is_bounded_and_visible_not_silent_loss():
    entered, release = Event(), Event()
    records = []

    class Disk:
        root = "/unused"

        def event(self, kind, **kwargs):
            if kind == "first":
                entered.set()
                assert release.wait(2)
            records.append(kind)

    recorder = AsyncRecorder(Disk(), capacity=2)
    recorder.start()
    try:
        recorder.event("first")
        assert entered.wait(1)
        recorder.event("second")
        with pytest.raises(RuntimeError, match="backlog exhausted"):
            recorder.event("not-accepted")
        assert recorder.worker.status()["free"] == 0
        release.set()
        recorder.worker.drain()
        assert records == ["first", "second"]
    finally:
        release.set()
        recorder.close()


def test_disabled_recorder_creates_no_worker():
    recorder = AsyncRecorder(SimpleNamespace(root=None))
    recorder.start()
    recorder.event("disabled")
    recorder.close()
    assert recorder.worker is None

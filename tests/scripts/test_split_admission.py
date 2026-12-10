"""Admission boundary tests: no model, native libraries, ROS, or hardware."""
from threading import Event
import pytest

from lerobot.scripts.pi05_ready_input import LatestReadyInput



def ready(p,version):
    with p.condition:
        assert p.condition.wait_for(lambda:p.ready is not None and p.ready.version==version,2)


def test_ready_input_cannot_run_without_commit_and_value_is_not_reprepared():
    calls=[]
    p=LatestReadyInput(lambda packet:calls.append(packet) or object());p.start()
    try:
        p.submit("frame",requires_commit=True);ready(p,1)
        assert p.take(0) is None
        selected=p.reserve_ready()
        assert selected.packet=="frame" and p.reserve_ready() is selected
        committed=p.commit(selected.version,("frame","fresh RTC"))
        result=p.take(0)
        assert result is committed and result.value is selected.value
        assert result.packet==("frame","fresh RTC")
        assert result.started_ns==selected.started_ns and result.finished_ns==selected.finished_ns
        assert calls==["frame"] and not p.retry(result)
        assert p.take(0) is None
        with pytest.raises(ValueError):p.commit(selected.version,"duplicate")
    finally:p.close()


def test_selection_does_not_wait_for_newer_image_and_pending_is_overwritten():
    entered,release=Event(),Event();calls=[]
    def prepare(value):
        calls.append(value)
        if value==2:entered.set();assert release.wait(2)
        return ("prepared",value)
    p=LatestReadyInput(prepare);p.start()
    try:
        p.submit(1,requires_commit=True);ready(p,1)
        p.submit(2,requires_commit=True);assert entered.wait(2)
        for i in range(3,1001):p.submit(i,requires_commit=True)
        selected=p.reserve_ready()
        assert selected.packet==1 and p.pending[2]==1000
        p.commit(selected.version,("source1","current context"))
        assert p.take(0).value==("prepared",1)
        release.set();ready(p,1000)
        assert p.take(0) is None
        assert p.reserve_ready().packet==1000
        assert calls==[1,2,1000]
    finally:release.set();p.close()


def test_new_ready_cannot_replace_reserved_or_committed_input():
    p=LatestReadyInput(lambda packet:object());p.start()
    try:
        p.submit(1,requires_commit=True);ready(p,1);a=p.reserve_ready()
        p.submit(2,requires_commit=True);ready(p,2)
        assert p.reserve_ready() is a
        admitted=p.commit(a.version,("source1","RTC from previous adopted result"))
        p.submit(3,requires_commit=True);ready(p,3)
        with pytest.raises(RuntimeError,match="awaiting inference"):p.reserve_ready()
        assert p.take(0) is admitted
        assert p.reserve_ready().packet==3
    finally:p.close()


@pytest.mark.parametrize("when",["reserved","committed"])
def test_reset_fences_selected_or_committed_work(when):
    p=LatestReadyInput(lambda x:x);p.start()
    try:
        p.submit("old",requires_commit=True);ready(p,1);old=p.reserve_ready()
        if when=="committed":p.commit(old.version,"old context")
        p.reset()
        assert p.take(0) is None and not p.is_current(old)
        with pytest.raises(ValueError):p.commit(old.version,"late context")
        p.submit("new",requires_commit=True);ready(p,2)
        new=p.reserve_ready()
        with pytest.raises(ValueError):p.commit(old.version,"wrong context")
        p.commit(new.version,"fresh context")
        assert p.take(0).packet=="fresh context"
    finally:p.close()


def test_failed_preparation_cannot_be_committed():
    def fail(_):raise ValueError("invalid input")
    p=LatestReadyInput(fail);p.start()
    try:
        p.submit("bad",requires_commit=True);ready(p,1)
        selected=p.reserve_ready()
        with pytest.raises(ValueError,match="invalid input"):p.commit(selected.version,"context")
        assert p.take(0) is None
    finally:p.close()


def test_close_fences_reserved_work():
    p=LatestReadyInput(lambda x:x);p.start()
    p.submit("source",requires_commit=True);ready(p,1);selected=p.reserve_ready()
    p.close()
    with pytest.raises(ValueError):p.commit(selected.version,"late")
    with pytest.raises(RuntimeError):p.reserve_ready()
    assert p.take(0) is None and not p.thread.is_alive()


def test_legacy_auto_admission_still_works():
    p=LatestReadyInput(lambda x:x*10);p.start()
    try:
        p.submit(1)
        result=p.take(2)
        assert result.value==10 and not result.requires_commit
        assert p.retry(result)
        assert p.take(2).value==10
        p.submit(2)
        assert p.take(2).value==20
    finally:p.close()

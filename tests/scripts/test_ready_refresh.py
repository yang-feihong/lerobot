from threading import Event

import pytest

from lerobot.scripts.pi05_ready_input import LatestReadyInput
from test_split_admission import ready


def test_refresh_does_not_withdraw_ready_or_wait_at_commit():
    entered, release = Event(), Event()
    def refresh(packet, value):
        entered.set()
        assert release.wait(3)
        return value+' refreshed'
    p = LatestReadyInput(lambda source:source, refresh=refresh)
    p.start()
    try:
        p.submit('source', requires_commit=True)
        ready(p,1)
        p.request_refresh()
        assert entered.wait(2)
        source = p.reserve_ready()
        committed = p.commit(source.version, 'source plus live RTC')
        assert p.take(0) is committed
        assert committed.value == 'source'
        release.set()
        p.close()
        assert p.ready is p.reserved is p.committed is None
    finally:
        release.set()
        p.close()


def test_refresh_updates_reservation_without_changing_source_identity():
    entered, release = Event(), Event()
    def refresh(packet, value):
        entered.set()
        assert release.wait(3)
        return value+1
    p = LatestReadyInput(lambda _:1, refresh=refresh)
    p.start()
    try:
        p.submit(object(), requires_commit=True)
        ready(p,1)
        source = p.reserve_ready()
        p.request_refresh()
        assert entered.wait(2)
        release.set()
        with p.condition:
            assert p.condition.wait_for(lambda:p.reserved.value==2,2)
        updated = p.reserve_ready()
        assert updated.packet is source.packet
        assert updated.version == source.version
        assert updated.finished_ns == source.finished_ns
        p.commit(source.version, source.packet)
        assert p.take(0).value == 2
    finally:
        release.set()
        p.close()


def test_refresh_cannot_reintroduce_reset_epoch_or_replace_new_source():
    entered, release = Event(), Event()
    def refresh(packet, value):
        entered.set()
        assert release.wait(3)
        return 'old derived context'
    p = LatestReadyInput(lambda x:x, refresh=refresh)
    p.start()
    try:
        p.submit('old', requires_commit=True)
        ready(p,1)
        p.request_refresh()
        assert entered.wait(2)
        p.reset()
        p.submit('new', requires_commit=True)
        release.set()
        ready(p,2)
        assert p.reserve_ready().value == 'new'
    finally:
        release.set()
        p.close()


def test_refresh_error_cannot_be_committed_as_valid_context():
    def refresh(packet, value):
        raise ValueError('bad derived context')
    p = LatestReadyInput(lambda x:x, refresh=refresh)
    p.start()
    try:
        p.submit('source', requires_commit=True)
        ready(p,1)
        p.request_refresh()
        with p.condition:
            assert p.condition.wait_for(lambda:p.ready.error is not None,2)
        selected = p.reserve_ready()
        with pytest.raises(ValueError,match='bad derived context'):
            p.commit(selected.version,'fresh execution info')
        assert p.take(0) is None
    finally:
        p.close()

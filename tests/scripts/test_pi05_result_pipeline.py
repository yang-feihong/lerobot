from threading import Event, Thread
import time

import pytest
from lerobot.scripts.pi05_result_pipeline import ResultSlots


def test_slow_postprocess_does_not_block_precredited_model_output():
    entered, release = Event(), Event()
    published = []

    def finish(value):
        if value == 1:
            entered.set()
            assert release.wait(3)
        return value

    slots = ResultSlots(finish, published.append, capacity=2)
    slots.start()
    try:
        first = slots.reserve()
        assert slots.submit(first, 1)
        assert entered.wait(1)
        second = slots.reserve()
        assert second is not None
        done = Event()
        producer = Thread(target=lambda: (slots.submit(second, 2), done.set()))
        producer.start()
        assert done.wait(0.2), "Depositing a reserved result waited for postprocessing"
        producer.join(1)
        assert slots.reserve() is None, "Capacity must be bounded before next inference"
        release.set()
        slots.drain()
        assert published == [1, 2]
    finally:
        release.set()
        slots.close()


def test_reset_rejects_old_reservations_and_suppresses_late_result():
    entered, release = Event(), Event()
    published = []

    def finish(value):
        entered.set()
        assert release.wait(3)
        return value

    slots = ResultSlots(finish, published.append, capacity=2)
    slots.start()
    try:
        active = slots.reserve()
        queued = slots.reserve()
        slots.submit(active, 1)
        assert entered.wait(1)
        slots.reset()
        assert not slots.submit(queued, 2)
        fresh = slots.reserve()
        assert fresh is not None
        assert not slots.cancel(queued)
        assert slots.cancel(fresh)
        release.set()
        slots.drain()
        assert published == []
    finally:
        release.set()
        slots.close()


def test_result_failure_is_fail_closed_before_new_admission():
    def fail(value):
        raise ValueError("postprocess failure")

    slots = ResultSlots(fail, lambda x: None)
    slots.start()
    slots.submit(slots.reserve(), 1)
    with pytest.raises(RuntimeError, match="processing failed"):
        slots.drain()
    with pytest.raises(RuntimeError):
        slots.reserve()
    with pytest.raises(RuntimeError):
        slots.close()


def test_cancelled_credit_cannot_be_used_after_slot_reuse():
    slots = ResultSlots(lambda x: x, lambda x: None, capacity=1)
    old = slots.reserve()
    assert slots.cancel(old)
    current = slots.reserve()
    assert old.slot == current.slot and old.version != current.version
    assert not slots.submit(old, 1) and not slots.cancel(old)
    assert slots.cancel(current)
    slots.close()

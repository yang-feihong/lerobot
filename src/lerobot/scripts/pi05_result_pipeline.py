"""Pre-reserved bounded output credits; no consumer work on the model thread.

Backpressure is explicit BEFORE admission. A model that owns a reservation
can deposit its result immediately even when the consumer is blocked.
"""

from collections import deque
from dataclasses import dataclass
from threading import Condition, Thread
import time


@dataclass(frozen=True)
class Reservation:
    slot: int
    version: int
    generation: int


class ResultSlots:
    def __init__(self, finish, publish, *, capacity=2, on_error=None, name="model-result-processing"):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Positive output capacity required")
        self.finish, self.publish = finish, publish
        self.on_error = on_error
        self.condition = Condition()
        self.free = deque(range(capacity))
        self.slots = {}
        self.pending = deque()
        self.generation = 0
        self.version = 0
        self.closed = False
        self.error = None
        self.thread = Thread(target=self._run, name=name, daemon=True)

    def start(self):
        self.thread.start()

    def check(self):
        if self.error is not None:
            raise RuntimeError("Model result processing failed") from self.error

    def status(self):
        with self.condition:
            return dict(
                free=len(self.free),
                reserved=sum(s == "reserved" for _, s, _ in self.slots.values()),
                queued=len(self.pending),
                processing=sum(s == "processing" for _, s, _ in self.slots.values()),
                generation=self.generation,
                closed=self.closed,
                error=None if self.error is None else f"{type(self.error).__name__}: {self.error}",
            )

    def reserve(self):
        with self.condition:
            self.check()
            if self.closed:
                raise RuntimeError("Result processing is closed")
            if not self.free:
                return None
            self.version += 1
            token = Reservation(self.free.popleft(), self.version, self.generation)
            self.slots[token.slot] = (token, "reserved", None)
            return token

    def wait_capacity(self, timeout=0.05):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.error is not None or self.free, timeout)
            self.check()
            return not self.closed and bool(self.free)

    def cancel(self, token):
        with self.condition:
            current = self.slots.get(token.slot)
            if current is None or current[:2] != (token, "reserved"):
                return False
            del self.slots[token.slot]
            self.free.append(token.slot)
            self.condition.notify_all()
            return True

    def submit(self, token, value):
        with self.condition:
            self.check()
            current = self.slots.get(token.slot)
            if self.closed or current is None or current[:2] != (token, "reserved"):
                return False
            self.slots[token.slot] = (token, "queued", value)
            self.pending.append(token)
            self.condition.notify_all()
            return True

    def reset(self):
        with self.condition:
            self.generation += 1
            self.pending.clear()
            for index, (token, state, value) in list(self.slots.items()):
                if state != "processing":
                    del self.slots[index]
                    self.free.append(index)
            self.condition.notify_all()

    def drain(self, timeout=5):
        with self.condition:
            if not self.condition.wait_for(lambda: self.error is not None or not self.slots, timeout):
                raise TimeoutError("Result slots did not drain")
            self.check()

    def close(self, timeout=5):
        with self.condition:
            self.closed = True
            self.reset()
            self.condition.notify_all()
        if self.thread.ident is not None:
            self.thread.join(timeout)
        if self.thread.is_alive():
            raise TimeoutError("Result processor did not stop")
        self.check()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending)
                if self.closed:
                    return
                token = self.pending.popleft()
                token, state, value = self.slots[token.slot]
                self.slots[token.slot] = (token, "processing", value)
            try:
                result = self.finish(value)
                # The engine publication callback must perform its epoch
                # check atomically too; never hold this lock over user work.
                with self.condition:
                    valid = not self.closed and token.generation == self.generation
                if valid:
                    self.publish(result)
            except BaseException as exc:
                with self.condition:
                    self.error = exc
                if self.on_error is not None:
                    self.on_error(exc)
            finally:
                with self.condition:
                    del self.slots[token.slot]
                    self.free.append(token.slot)
                    self.condition.notify_all()
            if self.error is not None:
                return


class AsyncRecorder:
    """Lossless bounded recording admission, never disk I/O on model thread.

    Sustained overflow is a visible terminal error, not a blocking write or
    silent record loss. Disabled recording starts no thread or queue.
    """

    def __init__(self, recorder, *, capacity=64):
        self.recorder = recorder
        self.root = recorder.root
        self.worker = None
        if self.root is not None:
            self.worker = ResultSlots(
                self._write, lambda value: None, capacity=capacity, name="model-recording"
            )

    def start(self):
        if self.worker is not None:
            with self.worker.condition:
                if self.worker.thread.ident is None:
                    self.worker.start()

    def _write(self, job):
        method, args, kwargs = job
        getattr(self.recorder, method)(*args, **kwargs)

    def _enqueue(self, method, *args, **kwargs):
        if self.worker is None:
            return
        token = self.worker.reserve()
        if token is None:
            raise RuntimeError("Recording backlog exhausted: stop admission, do not drop records")
        if not self.worker.submit(token, (method, args, kwargs)):
            raise RuntimeError("Recording was cancelled")

    def event(self, *args, **kwargs):
        kwargs.setdefault("wall_time_ns", time.time_ns())
        kwargs.setdefault("monotonic_ns", time.monotonic_ns())
        self._enqueue("event", *args, **kwargs)

    def observation(self, *args, **kwargs):
        self._enqueue("observation", *args, **kwargs)

    def action(self, *args, **kwargs):
        self._enqueue("action", *args, **kwargs)

    def check(self):
        if self.worker is not None:
            self.worker.check()

    def close(self):
        if self.worker is not None:
            self.start()
            try:
                self.worker.drain()
            finally:
                self.worker.close()

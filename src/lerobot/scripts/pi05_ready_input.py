"""One preparing, one replaceable pending, one latest ready observation.

Preparation never runs on the inference thread. A newer pending observation
does not prevent inference from consuming an already ready one.
"""
from dataclasses import dataclass
from threading import Condition, Thread
import time


@dataclass(frozen=True)
class ReadyInput:
    generation: int
    version: int
    packet: object
    value: object
    started_ns: int
    finished_ns: int
    error: Exception | None = None


class LatestReadyInput:
    def __init__(self, prepare):
        self.prepare = prepare
        self.condition = Condition()
        self.generation = 0
        self.version = 0
        self.pending = None
        self.ready = None
        self.closed = False
        self.thread = Thread(target=self._run, name="pi05-input-preparation", daemon=True)

    def start(self):
        self.thread.start()

    def reset(self):
        with self.condition:
            self.generation += 1
            self.pending = self.ready = None
            self.condition.notify_all()

    def submit(self, packet):
        with self.condition:
            if self.closed:
                raise RuntimeError("Input preparation is closed")
            self.version += 1
            self.pending = (self.generation, self.version, packet)
            self.condition.notify_all()

    def take(self, timeout=.25):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.ready is not None, timeout)
            result, self.ready = self.ready, None
            return result

    def is_current(self, result):
        with self.condition:
            return not self.closed and result.generation == self.generation

    def retry(self, result):
        """Reprepare a failed input only if no newer observation supersedes it."""
        with self.condition:
            if (self.closed or result.generation != self.generation
                    or result.version != self.version):
                return False
            self.pending = (self.generation, self.version, result.packet)
            self.condition.notify_all()
            return True

    def close(self):
        with self.condition:
            self.closed = True
            self.pending = self.ready = None
            self.condition.notify_all()
        if self.thread.ident is not None:
            self.thread.join(timeout=5)

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    return
                generation, version, packet = self.pending
                self.pending = None
            started = time.monotonic_ns()
            value, error = None, None
            try:
                value = self.prepare(packet)
            except Exception as exc:
                error = exc
            result = ReadyInput(generation, version, packet, value, started, time.monotonic_ns(), error)
            with self.condition:
                if not self.closed and generation == self.generation:
                    self.ready = result
                    self.condition.notify_all()

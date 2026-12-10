"""One preparing, one replaceable pending, one latest ready observation.

Preparation never runs on the inference thread. A newer pending observation
does not prevent inference from consuming an already ready one.
"""
from dataclasses import dataclass, replace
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
    requires_commit: bool = False


class LatestReadyInput:
    def __init__(self, prepare, *, refresh=None):
        self.prepare = prepare
        self.refresh_prepared = refresh
        self.refresh_requested = False
        self.condition = Condition()
        self.generation = 0
        self.version = 0
        self.pending = None
        self.ready = None
        self.reserved = None
        self.committed = None
        self.closed = False
        self.thread = Thread(target=self._run, name="pi05-input-preparation", daemon=True)

    def start(self):
        self.thread.start()

    def reset(self):
        with self.condition:
            self.generation += 1
            self.pending = self.ready = self.reserved = self.committed = None
            self.refresh_requested = False
            self.condition.notify_all()

    def request_refresh(self):
        """Refresh derived context without consuming or withdrawing ready input."""
        if self.refresh_prepared is None:
            return
        with self.condition:
            if not self.closed:
                self.refresh_requested = True
                self.condition.notify_all()

    def submit(self, packet, *, requires_commit=False):
        with self.condition:
            if self.closed:
                raise RuntimeError("Input preparation is closed")
            self.version += 1
            self.pending = (self.generation, self.version, packet, requires_commit)
            self.condition.notify_all()

    def reserve_ready(self):
        """Take an immutable completed input without waiting for newer work.

        A single reservation survives a newer ready value. The caller binds
        execution context only after obtaining this input's source identity.
        """
        with self.condition:
            if self.closed:
                raise RuntimeError('Input preparation is closed')
            if self.committed is not None:
                raise RuntimeError('A committed input is awaiting inference')
            if self.reserved is not None:
                return self.reserved
            if self.ready is None:
                return None
            if not self.ready.requires_commit:
                raise RuntimeError('Input is already admitted')
            self.reserved, self.ready = self.ready, None
            return self.reserved

    def commit(self, version, packet):
        """Admit exactly the selected input with separately bound context.

        The value and preparation timestamps are reused, never recomputed.
        Validation of packet source identity and RTC belongs to the engine.
        """
        with self.condition:
            selected = self.reserved
            if (self.closed or selected is None or selected.version != version
                    or selected.generation != self.generation):
                raise ValueError('Prepared input reservation is no longer valid')
            if selected.error is not None:
                self.reserved = None
                raise selected.error
            if self.committed is not None:
                raise RuntimeError('A committed input is awaiting inference')
            self.committed = replace(selected, packet=packet)
            self.reserved = None
            self.condition.notify_all()
            return self.committed

    def cancel_reservation(self, version):
        with self.condition:
            if self.reserved is None or self.reserved.version != version:
                return False
            self.reserved = None
            return True

    def wait_ready(self, timeout=.25):
        with self.condition:
            generation = self.generation
            self.condition.wait_for(lambda: self.closed or self.generation != generation
                                    or self.ready is not None, timeout)
            return not self.closed and self.generation == generation and self.ready is not None

    def take(self, timeout=.25):
        with self.condition:
            generation = self.generation
            self.condition.wait_for(lambda: self.closed or self.generation != generation or self.committed is not None
                                    or (self.ready is not None and not self.ready.requires_commit), timeout)
            if self.generation != generation:
                return None
            if self.committed is not None:
                result, self.committed = self.committed, None
            elif self.ready is not None and not self.ready.requires_commit:
                result, self.ready = self.ready, None
            else:
                result = None
            return result

    def is_current(self, result):
        with self.condition:
            return not self.closed and result.generation == self.generation

    def retry(self, result):
        """Reprepare a failed input only if no newer observation supersedes it."""
        with self.condition:
            if (self.closed or result.requires_commit or result.generation != self.generation
                    or result.version != self.version):
                return False
            self.pending = (self.generation, self.version, result.packet, False)
            self.condition.notify_all()
            return True

    def close(self):
        with self.condition:
            self.closed = True
            self.pending = self.ready = self.reserved = self.committed = None
            self.refresh_requested = False
            self.condition.notify_all()
        if self.thread.ident is not None:
            self.thread.join(timeout=5)

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending is not None or self.refresh_requested)
                if self.closed:
                    return
                selected = None
                if self.refresh_requested:
                    self.refresh_requested = False
                    selected = self.reserved or self.ready
                    if selected is not None and selected.error is not None:
                        selected = None
                if selected is None:
                    if self.pending is None:
                        continue
                    generation, version, packet, requires_commit = self.pending
                    self.pending = None
            started = time.monotonic_ns()
            value, error = None, None
            try:
                value = (self.prepare(packet) if selected is None else
                         self.refresh_prepared(selected.packet, selected.value))
            except Exception as exc:
                error = exc
            result = (ReadyInput(generation, version, packet, value, started, time.monotonic_ns(), error,
                                 requires_commit) if selected is None else replace(selected, value=value, error=error))
            with self.condition:
                if not self.closed and result.generation == self.generation:
                    if selected is None or self.ready is selected:
                        self.ready = result
                    elif self.reserved is selected:
                        self.reserved = result
                    self.condition.notify_all()

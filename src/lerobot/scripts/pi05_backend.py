"""In-process PI0.5 deployment backend; no HTTP or robot dependencies."""

from __future__ import annotations

from typing import Any, Callable


def prepared_input_identity(selected):
    if selected is None:
        return None
    if selected.error is not None:
        raise selected.error
    packet = selected.packet
    if packet.source_reference_ns < 0:
        raise ValueError('Prepared RTC input has no valid source reference timestamp')
    identity = dict(version=selected.version, control_epoch=packet.control_epoch,
                source_step=packet.sim_step,
                source_reference_ns=packet.source_reference_ns)
    history = getattr(packet, 'model_image_history', None)
    identity['input_sha256'] = getattr(history, 'input_sha256', None)
    return identity


class Pi05Backend:
    def __init__(self, engine: Any, api: Any, *, input_error: Callable[[str], Exception] = ValueError,
                 admission_factory=None, clock_id=None, clock_format=None, owns_engine=False):
        self.engine = engine
        self.owns_engine = owns_engine
        self.api = api
        self.resources = api.ImageResources()
        self.persistent_http = False
        self.array_transport = None
        self.closed = False
        self.input_error = input_error
        self.admission_factory, self.clock_id = admission_factory, clock_id
        self.clock_format, self.execution_clock = clock_format, None
        self.model_owned_supported = (admission_factory is not None
            and engine.input_spec().get('model_owned_rtc_supported') is True)
        self.admission = None
        self.preparation_mode = None

    def input_spec(self) -> dict[str, Any]:
        spec = self.engine.input_spec()
        return (dict(spec, model_owned_rtc_clock=self.clock_id, execution_clock_format=self.clock_format)
                if self.model_owned_supported else spec)

    def configure_clock(self, clock):
        if self.execution_clock is not None and clock is not self.execution_clock:
            raise ValueError('Execution clock provider is immutable within a session')
        self.execution_clock = clock

    def submit(self, prepared: Any) -> dict[str, Any]:
        return self._submit(prepared, preparation_only=False)

    def prepare(self, prepared: Any) -> dict[str, Any]:
        return self._submit(prepared, preparation_only=True)

    def _submit(self, prepared: Any, *, preparation_only: bool) -> dict[str, Any]:
        if self.closed:
            raise OSError("Backend session closed")
        with self.resources.lock:
            try:
                packet = self.api.decode_observation_packet(
                    bytes(prepared), prepared_values=prepared,
                    # Prepare-only inputs can be superseded before selection.
                    # Let the existing preparation/cache lane decode just the
                    # selected cache misses, not every uploaded history window.
                    decode_current=not preparation_only,
                    decode_window=not preparation_only, image_resources=self.resources,
                )
                self.engine.validate_input(packet)
                model_owned = preparation_only and bool(prepared.get('model_owned_rtc', False))
                if model_owned and not self.model_owned_supported:
                    raise ValueError('Backend does not support model-owned RTC admission')
                mode = 'model-owned' if model_owned else 'external'
                if self.preparation_mode is not None and mode != self.preparation_mode:
                    raise ValueError('RTC admission ownership is immutable inside a session')
                self.preparation_mode = mode
                if model_owned:
                    if self.admission is None:
                        # __getattr__ forwards reads through SwitchablePolicy, not
                        # writes. Bind admission to the actual inference owner;
                        # otherwise model_admission shadows only the wrapper and
                        # the worker waits forever for an external input commit.
                        owner = getattr(self.engine, 'runtime_owner', self.engine)
                        self.admission = self.admission_factory(owner, clock=self.execution_clock)
                    accepted = self.admission.submit(packet, confirmation=prepared)
                else:
                    accepted = (self.engine.submit(packet, preparation_only=True) if preparation_only
                                else self.engine.submit(packet))
                if accepted is False:
                    raise ValueError("Observation is older than the pending input")
            except (ValueError, KeyError, TypeError, OSError, EOFError) as exc:
                raise self.input_error(str(exc)) from exc
            acknowledgement: dict[str, Any] = {}
            if isinstance(packet.model_image_history, self.api.FlatImageHistory):
                history = packet.model_image_history
                self.resources.commit(history.wire_values, history.input_sha256)
                acknowledgement["image_input_sha256"] = history.input_sha256
            return acknowledgement

    def reserve_prepared(self, expected_epoch=None) -> dict[str, Any] | None:
        if self.closed:
            raise OSError('Backend session closed')
        if self.admission is not None:
            raise ValueError('Prepared input admission belongs to the model')
        return prepared_input_identity(self.engine.reserve_ready_input(expected_epoch))

    def commit_prepared(self, version: int, *, request_id: int, rtc: dict[str, int]) -> dict[str, Any]:
        if self.closed:
            raise OSError('Backend session closed')
        selected = self.engine.commit_ready_input(version, request_id=request_id, rtc=rtc)
        return dict(source_step=selected.packet.sim_step)

    def cancel_prepared(self, version):
        if self.closed:
            raise OSError('Backend session closed')
        return self.engine.cancel_ready_input(version)

    def poll(self, after: int, wait_ms: int = 0) -> dict[str, Any] | None:
        if self.closed:
            raise OSError("Backend session closed")
        self._check_failure()
        if self.admission is not None:
            self.admission.check()
        record = getattr(self.engine,"next_after",self.engine.latest_after)(after, wait_ms)
        self._check_failure()
        if record is None:
            return None
        values = self.api.action_packet_values(record)
        if self.admission is not None:
            timing = self.admission.result_timing(record.sequence)
            if timing is not None:
                values.update(('execution_' + name, self.api.np.asarray(value))
                              for name, value in timing.items())
        return values

    def _check_failure(self):
        error = getattr(self.engine, '_last_error', None)
        if error is not None:
            raise RuntimeError('inference_failed: ' + str(error))

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.admission is not None:
            self.admission.close()
        if self.owns_engine:
            self.engine.stop()

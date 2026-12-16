"""Actual model loop, prediction, postprocessing and record publication on CPU.

Only the neural forward is replaced. This proves scheduler isolation, not a
physical RTC session's ability to bypass real-adoption causal dependencies.
"""

from dataclasses import replace
from threading import Condition, Event, Lock, Thread, current_thread
from types import SimpleNamespace as NS
import time

import numpy as np
import pytest
import torch
from lerobot.policies.rtc import RTCConfig
from lerobot.scripts import pi05_vla_server as api
from lerobot.scripts.pi05_ready_input import LatestReadyInput
from lerobot.scripts.pi05_result_pipeline import ResultSlots, AsyncRecorder
from lerobot.scripts.pi05_processor_cache import PostprocessInputContext
from test_pi05_vla_server import EXECUTION_ACTION_NAMES


def packet(step, epoch=7):
    return NS(
        scheduling_mode="RTC",
        control_epoch=epoch,
        sim_step=step,
        server_received_ns=0,
        inference_delay_steps=0,
        rtc_reference_sequence=-1,
        rtc_reference_offset=0,
        rtc_execution_horizon=0,
        request_id=step,
        active_sequence=-1,
        active_index=0,
        executed_ee_target=np.zeros(9, np.float32),
        actual_ee_state=np.ones(9, np.float32),
        state_names=api.B2_GLOBAL_POSE_NAMES,
        state=np.zeros(3, np.float32),
    )


def engine(postprocessor=None, recorder=None, prepare=None):
    p = api.AsyncRTCPolicy.__new__(api.AsyncRTCPolicy)
    p._stop = Event()
    p._warmup_requested = Event()
    p._worker_cleanup = None
    p._mailbox_condition = Condition()
    p._model_lock = Lock()
    p._preparation_lock = Lock()
    p._postprocess_lock = Lock()
    p._records_lock = Condition()
    p._records = {}
    p._latest_record = None
    p._generated_reference = None
    p._model_revision = 0
    p.model_admission = None
    p._inference_count = 0
    p._request_gate = Lock()
    p._control_epoch = 7
    p._mailbox = None
    p._mailbox_version = 0
    p._last_inferred_version = 0
    p._last_error = None
    p._last_error_traceback = None
    p._next_sequence = 1
    p.chunk_scheduling_mode = "RTC"
    p.rtc_config = RTCConfig(enabled=True)
    p.device = torch.device("cpu")
    p.training_rtc_max_delay = 0
    p.supported_scheduling_modes = ("SYNC", "RTC")
    p.model_action_names = (*api.B2_EXECUTION_VELOCITY_NAMES, *api.EE_DELTA_ACTION_NAMES, "gripper_target")
    p.postprocessed_action_names = p.model_action_names
    p.action_names = EXECUTION_ACTION_NAMES
    p.discrete_action_training_mode = "continuous_flow"
    p.arm_mode_encoding = None
    p.gripper_target_representation = "continuous_position"
    p.gripper_negative_value = -1.0471976
    p.gripper_nonnegative_value = 0.0
    p.z1_action_representation = "ee_delta"
    p.ee_delta_reference = "current_state"
    p.b2_action_representation = "velocity"
    p.b2_execution_mode = "velocity_chunk"
    p.reset_preset_catalog = None
    p.stop_on_model_task_complete = False
    p._task_complete_latched = False
    p.b2_velocity_smoothing_time_constant_s = 0.0
    p.low_level_hz = 50.0
    p.preprocessor = lambda value: value
    p.postprocessor = postprocessor or (lambda value: value)
    p._postprocess_input_context = PostprocessInputContext(NS(steps=[]))
    p._b2_velocity_filter_context = lambda _: (torch.zeros(3), None)
    p._make_batch = lambda value: api._RecordedImageBatch(source=value.sim_step)
    p.calls = []
    p.called = Condition()
    buffer = torch.zeros(1, 2, len(p.model_action_names))

    def predict(batch, **kwargs):
        assert p._model_lock.locked()
        buffer.fill_(batch["source"])
        with p.called:
            p.calls.append((batch["source"], current_thread().name))
            p.called.notify_all()
        return buffer  # Deliberately reused model-owned output storage.

    p.policy = NS(predict_action_chunk_in_eval=predict)
    p.recorder = recorder or AsyncRecorder(NS(root=None))
    p._input_pipeline = LatestReadyInput(prepare or p._prepare_input)
    p._result_pipeline = ResultSlots(p._finish_prediction, p._publish_finished, on_error=p._result_failed)
    p._worker = Thread(target=p._run, name="actual-model-thread")
    p.recorder.start()
    p._result_pipeline.start()
    p._input_pipeline.start()
    p._worker.start()
    return p


def wait_calls(p, count):
    with p.called:
        assert p.called.wait_for(lambda: len(p.calls) >= count, 2)


@pytest.mark.parametrize('where', ['prepare', 'model'])
def test_worker_failure_stops_once_instead_of_silently_retrying(where):
    calls = []
    def fail(value, **kwargs):
        calls.append(value)
        raise RuntimeError('injected terminal inference error')
    p = engine(prepare=fail if where == 'prepare' else None)
    if where == 'model':
        p.policy.predict_action_chunk_in_eval = fail
    try:
        p.submit(packet(1))
        p._worker.join(timeout=2)
        assert not p._worker.is_alive()
        assert len(calls)==1
        assert 'injected terminal inference error' in p._last_error
        assert p._stop.is_set()
    finally:
        p.stop()


def wait_record(p, sequence):
    with p._records_lock:
        assert p._records_lock.wait_for(lambda: p._latest_record and p._latest_record.sequence >= sequence, 2)


def test_slow_postprocessing_does_not_hold_model_thread_or_reused_output():
    entered, release = Event(), Event()
    holders = []

    def finish(actions):
        p = holders[0]
        assert current_thread().name == "model-result-processing"
        assert not p._model_lock.locked()
        if float(actions[0, 0, 0]) == 1:
            entered.set()
            assert release.wait(3)
        return actions

    p = engine(postprocessor=finish)
    holders.append(p)
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        p.submit(packet(2))
        wait_calls(p, 2)
        assert [name for _, name in p.calls] == ["actual-model-thread"] * 2
        assert not p._records
        release.set()
        wait_record(p, 2)
        assert torch.all(p._records[1].original == 1)
        assert torch.all(p._records[2].original == 2)
        for record in p._records.values():
            assert (
                record.inference_started_ns
                <= record.prediction_finished_ns
                <= record.postprocess_started_ns
                <= record.inference_finished_ns
            )
    finally:
        release.set()
        p.stop()


def test_slow_disk_recorder_is_not_model_or_postprocessing_work():
    entered, release = Event(), Event()
    writes = []

    class Disk:
        root = "/unused-test-recorder"

        def event(self, *args, **kwargs):
            pass

        def observation(self, *args):
            pass

        def action(self, value):
            if value.sequence == 1:
                entered.set()
                assert release.wait(3)
            writes.append(value.sequence)

    p = engine(recorder=AsyncRecorder(Disk()))
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        p.submit(packet(2))
        wait_calls(p, 2)
        wait_record(p, 2)
        assert writes == []
        release.set()
        p.recorder.worker.drain()
        assert writes == [1, 2]
    finally:
        release.set()
        p.stop()


def test_epoch_reset_while_old_postprocessor_busy_cannot_publish_old_result():
    entered, release = Event(), Event()

    def finish(actions):
        if float(actions[0, 0, 0]) == 1:
            entered.set()
            assert release.wait(3)
        return actions

    p = engine(postprocessor=finish)
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        p.submit(packet(2, epoch=8))
        wait_calls(p, 2)
        release.set()
        wait_record(p, 2)
        assert list(p._records) == [2] and p._records[2].control_epoch == 8
    finally:
        release.set()
        p.stop()


def test_postprocessor_failure_stops_admission_without_repeating_forward():
    def finish(actions):
        raise ValueError("bad result")

    p = engine(postprocessor=finish)
    try:
        p.submit(packet(1))
        assert p._stop.wait(2)
        assert len(p.calls) == 1 and "bad result" in p._last_error
        with pytest.raises(api.InferenceBusyError):
            p.submit(packet(2))
    finally:
        with pytest.raises(RuntimeError, match="processing failed"):
            p.stop()


def test_model_reset_during_old_postprocess_preserves_new_model_context():
    entered, release = Event(), Event()
    finished = []

    def old(actions):
        entered.set()
        assert release.wait(3)
        finished.append("old")
        return actions

    def new(actions):
        finished.append("new")
        return actions

    p = engine(postprocessor=old)
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        with p._model_lock, p._preparation_lock:
            p.postprocessor = new
            p._reset_runtime_after_model_switch()
        p.submit(packet(2))
        wait_calls(p, 2)
        release.set()
        wait_record(p, 2)
        assert finished == ["old", "new"]
        assert list(p._records) == [2]
    finally:
        release.set()
        p.stop()


def test_stop_timeout_is_explicit_and_late_native_output_is_not_published():
    entered, release = Event(), Event()
    p = engine()
    predict = p.policy.predict_action_chunk_in_eval

    def blocked(batch, **kwargs):
        entered.set()
        assert release.wait(3)
        return predict(batch, **kwargs)

    p.policy.predict_action_chunk_in_eval = blocked
    join = p._worker.join
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        # Simulate expiry of the join deadline without a five-second test.
        p._worker.join = lambda timeout: None
        with pytest.raises(TimeoutError, match="native ownership"):
            p.stop()
        assert p._worker.is_alive() and p._stop.is_set()
        release.set()
        join(2)
        assert not p._worker.is_alive() and not p._records
    finally:
        release.set()
        p._worker.join = join
        p.stop()


def test_model_reset_epoch_clear_and_result_clear_share_submit_fence():
    p = engine()
    records_lock = p._records_lock
    checks = []

    class ResetFence(Condition):
        def __enter__(self):
            assert p._mailbox_condition._is_owned(), "reset opened submit fence before clearing records"
            return super().__enter__()

        def __exit__(self, *args):
            assert p._control_epoch is None and not p._records
            checks.append(True)
            return super().__exit__(*args)

    try:
        with p._model_lock, p._preparation_lock:
            p._records_lock = ResetFence()
            p._reset_runtime_after_model_switch()
            p._records_lock = records_lock
        assert checks == [True]
    finally:
        p._records_lock = records_lock
        p.stop()


def test_slow_native_audit_sink_does_not_hold_model_or_mix_call_metrics():
    entered, release = Event(), Event()
    logs = []

    class Disk:
        root = '/unused-native-audit'
        def event(self, *args, **kwargs):
            pass
        def observation(self, packet):
            pass
        def action(self, record):
            assert current_thread().name == "model-recording"
            if record.sequence == 1:
                entered.set()
                assert release.wait(3)
            logs.append(record.native_rpc_metrics['call'])

    p = engine(recorder=AsyncRecorder(Disk()))
    predict = p.policy.predict_action_chunk_in_eval
    p.policy.runner = NS()

    def native(batch, **kwargs):
        p.policy.runner.native_rpc_metrics = dict(
            call=batch["source"], mode="infer_prepared", api_ms=1.0, rpc_ms=2.0, owner_pid=123
        )
        return predict(batch, **kwargs)

    p.policy.predict_action_chunk_in_eval = native
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        p.submit(packet(2))
        wait_calls(p, 2)
        wait_record(p, 2)
        assert p._records[1].native_rpc_metrics["call"] == 1
        release.set()
        p.recorder.worker.drain()
        p._result_pipeline.drain()
        assert logs == [1, 2]
        assert p._records[2].native_rpc_metrics["call"] == 2
    finally:
        release.set()
        p.stop()


def test_stop_reports_still_running_input_preparation_without_publishing_it():
    entered, release = Event(), Event()
    p = engine()
    make_batch = p._make_batch

    def blocked(source):
        entered.set()
        assert release.wait(3)
        return make_batch(source)

    p._make_batch = blocked
    thread = p._input_pipeline.thread
    join = thread.join
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        thread.join = lambda timeout: None
        with pytest.raises(TimeoutError, match="source ownership"):
            p.stop()
        assert thread.is_alive() and not p._records
        release.set()
        join(2)
        assert not thread.is_alive() and not p.calls
    finally:
        release.set()
        thread.join = join
        p.stop()


def test_recording_queue_rejection_prevents_publication_and_repeat_forward():
    class RejectedRecorder(AsyncRecorder):
        def action(self, record):
            raise RuntimeError("Recording backlog exhausted")

    p = engine(recorder=RejectedRecorder(NS(root=None)))
    try:
        p.submit(packet(1))
        assert p._stop.wait(2)
        assert not p._records and p._latest_record is None
        assert len(p.calls) == 1 and "backlog exhausted" in p._last_error
    finally:
        with pytest.raises(RuntimeError, match="processing failed"):
            p.stop()


def test_newer_preparation_does_not_delay_completed_input_selection():
    entered, release, first_ready = Event(), Event(), Event()
    holder = []

    def prepare(value):
        if value.sim_step == 2:
            entered.set()
            assert release.wait(3)
        result = holder[0]._prepare_input(value)
        if value.sim_step == 1:
            first_ready.set()
        return result

    p = engine(prepare=prepare)
    holder.append(p)
    try:
        # Hold the model lock, not the preparation lock, until both lanes are in flight.
        with p._model_lock:
            p.submit(packet(1))
            assert first_ready.wait(2)
            p.submit(packet(2))
            assert entered.wait(2)
        wait_calls(p, 1)
        assert p.calls[0][0] == 1
    finally:
        release.set()
        p.stop()


def test_full_output_capacity_blocks_new_admission_but_keeps_latest_ready_input():
    entered, release = Event(), Event()

    def finish(actions):
        if float(actions[0, 0, 0]) == 1:
            entered.set()
            assert release.wait(3)
        return actions

    p = engine(postprocessor=finish)
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        p.submit(packet(2))
        wait_calls(p, 2)
        with p._result_pipeline.condition:
            assert p._result_pipeline.condition.wait_for(lambda: len(p._result_pipeline.pending) == 1, 2)
        p.submit(packet(3))
        p.submit(packet(4))
        with p._input_pipeline.condition:
            assert p._input_pipeline.condition.wait_for(
                lambda: p._input_pipeline.ready is not None and p._input_pipeline.ready.packet.sim_step == 4,
                2,
            )
        assert [step for step, _ in p.calls] == [1, 2]
        release.set()
        wait_calls(p, 3)
        wait_record(p, 3)
        assert [step for step, _ in p.calls] == [1, 2, 4]
        assert p._records[3].source_step == 4
    finally:
        release.set()
        p.stop()


def test_worker_cannot_skip_generated_predecessor_while_its_postprocess_is_pending():
    entered,release=Event(),Event()
    def finish(actions):
        if actions[0,0,0]==2:
            entered.set();assert release.wait(3)
        return actions
    p=engine(postprocessor=finish)
    try:
        p.submit(packet(1));wait_record(p,1)
        p.submit(packet(2));assert entered.wait(2)
        assert p._last_predicted_sequence==2 and p._latest_record.sequence==1
        stale=packet(3)
        stale.rtc_reference_sequence=1
        with pytest.raises(ValueError,match='immediately preceding'):
            p._previous_prefix(stale)
        release.set();wait_record(p,2)
        assert len(p.calls)==2
    finally:
        release.set();p.stop()


def test_native_cleanup_failure_is_visible_after_worker_thread_exits():
    p=engine()
    def fail():
        raise OSError('native owner could not be released')
    p._worker_cleanup=fail
    with pytest.raises(RuntimeError,match='resources may still be owned'):
        p.stop()
    assert not p._worker.is_alive() and 'could not be released' in p._last_error


def test_slow_decode_does_not_block_forward_and_logits_and_decoder_are_owned():
    entered, release = Event(), Event()
    decoders = []
    p = engine()
    forward = p.policy.predict_action_chunk_in_eval
    logits = torch.empty(1, 2, 3)

    def raw(batch, **kwargs):
        logits.fill_(batch["source"])
        return forward(batch, **kwargs), {"head": logits}

    p.policy.predict_action_chunk_raw_in_eval = raw

    def old(sampled, **kwargs):
        assert current_thread().name == "model-result-processing"
        entered.set()
        assert release.wait(3)
        actions, owned_logits = sampled
        assert actions.eq(1).all() and owned_logits["head"].eq(1).all()
        decoders.append("old")
        return actions

    def new(sampled, **kwargs):
        actions, owned_logits = sampled
        assert actions.eq(2).all() and owned_logits["head"].eq(2).all()
        decoders.append("new")
        return actions

    p._model_output_decoder = old
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        p._model_output_decoder = new
        p.submit(packet(2))
        wait_calls(p, 2)
        assert not p._records
        release.set()
        wait_record(p, 2)
        assert decoders == ["old", "new"]
        assert p._records[1].original.eq(1).all() and p._records[2].original.eq(2).all()
    finally:
        release.set()
        p.stop()

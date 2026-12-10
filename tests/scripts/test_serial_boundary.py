"""Metadata is fixed at load; output context retains immutable prior records."""
from threading import Event, current_thread
from types import SimpleNamespace as NS

import torch

from lerobot.scripts import pi05_vla_server as api
from test_engine_output_pipeline import engine, packet, wait_record


def test_rtc_scale_metadata_is_not_recomputed_during_admission(monkeypatch):
    p = api.AsyncRTCPolicy.__new__(api.AsyncRTCPolicy)
    p.b2_action_representation = 'pose_delta'
    p.z1_action_representation = 'ee_state_delta'
    p.model_action_names = ('b2_delta_x','b2_delta_y','b2_delta_yaw',*api.EE_DELTA_ACTION_NAMES)
    p._action_unnormalizer = NS(enabled=True)
    calls = []
    def check(normalizer, names, group):
        calls.append(normalizer)
        return normalizer.enabled
    monkeypatch.setattr(api, '_rtc_reanchor_group_is_well_conditioned', check)
    assert p._rtc_reanchor_status[:2] == (True, True)
    for _ in range(30):
        assert p._rtc_reanchor_status[:2] == (True, True)
    assert len(calls) == 2
    p._action_unnormalizer = NS(enabled=False)
    p.__dict__.pop('_rtc_reanchor_status')
    assert p._rtc_reanchor_status[:2] == (False, False)
    assert len(calls) == 4


def test_filter_context_is_output_work_and_keeps_prior_record_on_eviction(monkeypatch):
    entered, release = Event(), Event()
    observations = []
    original = api.AsyncRTCPolicy._b2_velocity_filter_context
    def context(self, source):
        assert current_thread().name == 'model-result-processing'
        value = original(self, source)
        observations.append(value)
        return value
    monkeypatch.setattr(api.AsyncRTCPolicy, '_b2_velocity_filter_context', context)
    def finish(actions):
        entered.set()
        assert release.wait(3)
        return actions
    p = engine(postprocessor=finish)
    p.__dict__.pop('_b2_velocity_filter_context')
    p._records[9] = NS(processed=torch.ones(4, len(p.action_names)))
    try:
        source = packet(1)
        source.active_sequence, source.active_index = 9, 1
        p.submit(source)
        assert entered.wait(2)
        with p._records_lock:
            p._records.clear()
        release.set()
        wait_record(p, 1)
        assert len(observations) == 1
        assert torch.equal(observations[0][0], torch.ones(3))
        assert torch.equal(observations[0][1], torch.ones(3,3))
    finally:
        release.set()
        p.stop()

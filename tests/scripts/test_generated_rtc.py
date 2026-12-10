"""Actual engine loop: generated RTC data precedes public/execution results."""
from threading import Event

import numpy as np
import torch

from test_engine_output_pipeline import engine, packet, wait_calls, wait_record
from test_prepared_rtc import configured


def test_successor_uses_immediate_generated_prefix_while_public_postprocess_is_blocked():
    entered, release = Event(), Event()

    def slow(actions):
        if actions[0, 0, 0].item() == 1:
            entered.set()
            assert release.wait(3)
        return actions

    p = engine(postprocessor=slow)
    forward = p.policy.predict_action_chunk_in_eval
    conditioning = []

    def predict(batch, **kwargs):
        conditioning.append(kwargs)
        return forward(batch, **kwargs)

    p.policy.predict_action_chunk_in_eval = predict
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        assert p._generated_reference.sequence == 1
        assert p._latest_record is None and not p._records
        next_input = packet(2)
        next_input.rtc_reference_sequence = 1
        next_input.rtc_reference_offset = 1
        next_input.rtc_execution_horizon = 1
        assert next_input.active_sequence == -1 and next_input.active_index == 0
        p.submit(next_input)
        wait_calls(p, 2)
        assert p._latest_record is None and not p._records
        torch.testing.assert_close(conditioning[1]['prev_chunk_left_over'],
            torch.ones(1, len(p.model_action_names)), rtol=0, atol=0)
        assert p._rtc_reference == (1, 1, 1)
        release.set()
        wait_record(p, 2)
        assert p._records[2].rtc_reference_sequence == 1
        assert p._records[2].rtc_reference_offset == 1
        assert p._records[1].original.eq(1).all()
        assert p._records[2].original.eq(2).all()
    finally:
        release.set()
        p.stop()


def test_old_epoch_decoder_cannot_publish_generated_data_after_reset():
    entered, release = Event(), Event()
    p = engine()
    p.policy.predict_action_chunk_raw_in_eval = p.policy.predict_action_chunk_in_eval

    def decoder(actions, **kwargs):
        if actions[0, 0, 0].item() == 1:
            entered.set()
            assert release.wait(3)
        return actions

    p._model_output_decoder = decoder
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        assert p._generated_reference is None
        p.submit(packet(2, epoch=8))
        wait_calls(p, 2)
        assert p._generated_reference is None
        release.set()
        wait_record(p, 2)
        assert p._generated_reference.sequence == 2
        assert p._generated_reference.control_epoch == 8
        assert list(p._records) == [2]
    finally:
        release.set()
        p.stop()


def test_model_generated_pose_delta_and_ee_state_delta_reanchor_without_publication():
    entered, release = Event(), Event()
    p, first, previous = configured()
    p._next_sequence = 8
    forward = p.policy.predict_action_chunk_in_eval
    conditions = []
    predictions = []

    def predict(batch, **kwargs):
        conditions.append(kwargs)
        forward(batch, **kwargs)
        owned = previous.original.unsqueeze(0).clone()
        predictions.append(owned.clone())
        return owned

    def slow(actions):
        if not entered.is_set():
            entered.set()
            assert release.wait(3)
        return actions

    p.policy.predict_action_chunk_in_eval = predict
    p.postprocessor = slow
    try:
        p.submit(first)
        assert entered.wait(2)
        generated = p._generated_reference
        assert generated.sequence == 8 and 8 not in p._records
        assert p._latest_record is previous
        successor = packet(12)
        successor.state = np.array([.2, -.1, .3], np.float32)
        successor.actual_ee_state = np.array([1, 0, 0, 0, 1, 0, .4, .1, .2], np.float32)
        successor.rtc_reference_sequence = 8
        successor.rtc_reference_offset = 1
        successor.rtc_execution_horizon = 25
        expected = p._reanchor_rtc_prefix(generated.original.clone(), generated, successor)[1:]
        assert successor.active_sequence == -1 and successor.active_index == 0
        p.submit(successor)
        wait_calls(p, 2)
        torch.testing.assert_close(conditions[1]['prev_chunk_left_over'], expected, rtol=1e-5, atol=1e-6)
        assert 8 not in p._records and 9 not in p._records
        release.set()
        wait_record(p, 9)
        assert p._records[9].rtc_reference_sequence == 8
        torch.testing.assert_close(p._records[8].original, predictions[0].squeeze(0), rtol=0, atol=0)
        np.testing.assert_array_equal(p._records[8].ee_anchor, generated.ee_anchor)
        np.testing.assert_array_equal(p._records[8].b2_anchor, generated.b2_anchor)
    finally:
        release.set()
        p.stop()


def test_model_switch_fences_unfinished_reference_even_if_epoch_is_reused():
    entered, release = Event(), Event()
    p = engine()
    p.policy.predict_action_chunk_raw_in_eval = p.policy.predict_action_chunk_in_eval

    def decoder(actions, **kwargs):
        entered.set()
        assert release.wait(3)
        return actions

    p._model_output_decoder = decoder
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        with p._model_lock, p._preparation_lock:
            p._reset_runtime_after_model_switch()
        assert p._generated_reference is None
        release.set()
        p._result_pipeline.drain()
        assert p._generated_reference is None and not p._records
    finally:
        release.set()
        p.stop()


def test_stop_fences_unfinished_generated_reference():
    entered, release = Event(), Event()
    p = engine()
    p.policy.predict_action_chunk_raw_in_eval = p.policy.predict_action_chunk_in_eval

    def decoder(actions, **kwargs):
        entered.set()
        assert release.wait(3)
        return actions

    p._model_output_decoder = decoder
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        p._stop.set()
        release.set()
        p._result_pipeline.drain()
        assert p._generated_reference is None and not p._records
    finally:
        release.set()
        p.stop()

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.processor import UnnormalizerProcessorStep
from lerobot.scripts.pi05_vla_server import _rtc_action_normalizer
from test_engine_output_pipeline import engine, packet


def configured():
    p = engine()
    p.b2_action_representation = 'pose_delta'
    p.z1_action_representation = 'ee_state_delta'
    p.model_action_names = ('b2_delta_x','b2_delta_y','b2_delta_yaw',*p.model_action_names[3:])
    p._action_unnormalizer = UnnormalizerProcessorStep(
        features={'action':PolicyFeature(FeatureType.ACTION,(len(p.model_action_names),))},
        norm_map={FeatureType.ACTION:NormalizationMode.IDENTITY})
    p._action_normalizer = _rtc_action_normalizer(p._action_unnormalizer,'cpu')
    original = torch.randn(50,len(p.model_action_names),generator=torch.Generator().manual_seed(3))*.02
    original[:,3:9] += torch.tensor([1,0,0,0,1,0])
    previous = NS(sequence=7,source_step=0,control_epoch=7,original=original,
        b2_anchor=np.array([.3,.4,.1],np.float32),ee_anchor=np.array([1,0,0,0,1,0,.2,.3,.4],np.float32))
    p._latest_record = p._records[7] = previous
    p._generated_reference = previous
    p._last_predicted_sequence = 7
    source = packet(11)
    source.actual_ee_state = np.array([1,0,0,0,1,0,.1,.2,.3],np.float32)
    source.rtc_reference_sequence,source.rtc_reference_offset = 7,11
    source.rtc_execution_horizon = 25
    return p,source,previous


@pytest.mark.parametrize('mode',['inference','training'])
def test_cached_reanchor_preserves_conditioning_and_rejects_wrong_record(mode):
    p,source,previous = configured()
    p.rtc_config.mode = mode
    p.training_rtc_max_delay = 4
    try:
        prepared = p._prepare_input(source)
        assert prepared.rtc_prefix[0] is previous
        baseline = p._rtc_conditioning(source,0)
        calls = []
        original = p._reanchor_rtc_prefix
        p._reanchor_rtc_prefix = lambda *args:calls.append(1) or original(*args)
        actual = p._rtc_conditioning(source,0,prepared.rtc_prefix)
        assert calls == []
        torch.testing.assert_close(actual['prev_chunk_left_over'],baseline['prev_chunk_left_over'],rtol=1e-5,atol=1e-6)
        wrong = NS(**vars(previous))
        p._rtc_conditioning(source,0,(wrong,prepared.rtc_prefix[1]))
        assert calls == [1]
        source.rtc_reference_sequence = 6
        with pytest.raises(ValueError,match='immediately preceding'):
            p._rtc_conditioning(source,0,prepared.rtc_prefix)
        source.rtc_reference_sequence,source.rtc_reference_offset = 7,10
        with pytest.raises(ValueError,match='source steps'):
            p._rtc_conditioning(source,0,prepared.rtc_prefix)
    finally:
        p.stop()


def test_prepared_rtc_context_has_no_image_or_noise_repreparation():
    p,source,previous = configured()
    try:
        p._generated_reference = None
        value = p._prepare_input(source)
        assert value.rtc_prefix is None
        p._generated_reference = previous
        p._make_batch = lambda _:pytest.fail('refresh rebuilt source batch')
        refreshed = p._refresh_input(source,value)
        assert refreshed.rtc_prefix[0] is previous
        assert refreshed.batch is value.batch
        assert refreshed.images is value.images and refreshed.noise is value.noise
        assert p._refresh_input(source,refreshed) is refreshed
        p._generated_reference = NS(**{**vars(previous),'control_epoch':8})
        assert p._refresh_input(source,refreshed).rtc_prefix is None
    finally:
        p.stop()

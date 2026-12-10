from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from lerobot.scripts.pi05_ready_input import LatestReadyInput


def wait_ready(pipeline, version):
    with pipeline.condition:
        assert pipeline.condition.wait_for(
            lambda: pipeline.ready is not None and pipeline.ready.version == version, timeout=2
        )


def test_preparation_is_parallel_pending_is_bounded_and_ready_never_waits_for_newest():
    started, release = Event(), Event()
    calls, thread_ids = [], []

    def prepare(packet):
        calls.append(packet)
        thread_ids.append(get_ident())
        if packet == 2:
            started.set()
            assert release.wait(2)
        return packet * 10

    pipeline = LatestReadyInput(prepare)
    pipeline.start()
    try:
        pipeline.submit(1)
        wait_ready(pipeline, 1)
        pipeline.submit(2)
        assert started.wait(2)
        for packet in range(3, 1001):
            pipeline.submit(packet)
        ready = pipeline.take(timeout=0)
        assert ready.packet == 1 and ready.value == 10
        assert pipeline.pending[2] == 1000
        release.set()
        wait_ready(pipeline, 1000)
        assert pipeline.take(0).value == 10000
        assert calls == [1, 2, 1000]
        assert set(thread_ids) == {pipeline.thread.ident}
        assert pipeline.thread.ident != get_ident()
    finally:
        release.set()
        pipeline.close()
    assert not pipeline.thread.is_alive()


def test_reset_invalidates_inflight_and_taken_ready_values():
    started, release = Event(), Event()

    def prepare(packet):
        if packet == 'old':
            started.set()
            assert release.wait(2)
        return packet

    pipeline = LatestReadyInput(prepare)
    pipeline.start()
    try:
        pipeline.submit('old')
        assert started.wait(2)
        pipeline.reset()
        pipeline.submit('new')
        release.set()
        wait_ready(pipeline, 2)
        ready = pipeline.take(0)
        assert ready.packet == 'new' and pipeline.is_current(ready)
        pipeline.reset()
        assert not pipeline.is_current(ready)
        assert pipeline.take(0) is None
    finally:
        release.set()
        pipeline.close()


def test_preparation_error_is_observable_and_does_not_kill_thread():
    def prepare(packet):
        if packet == 1:
            raise ValueError('bad image')
        return packet

    pipeline = LatestReadyInput(prepare)
    pipeline.start()
    try:
        pipeline.submit(1)
        ready = pipeline.take(2)
        assert isinstance(ready.error, ValueError)
        pipeline.submit(2)
        assert pipeline.take(2).value == 2
    finally:
        pipeline.close()


@pytest.mark.parametrize('mem', [False, True])
@pytest.mark.parametrize('device', ['cpu','cuda'])
def test_local_prepared_images_preserve_pixels_camera_order_and_mem_masks(mem,device):
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.utils.constants import ACTION, OBS_STATE, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

    keys = ('observation.images.base', 'observation.images.wrist')
    policy = PI05Policy.__new__(PI05Policy)
    torch.nn.Module.__init__(policy)
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    policy.register_parameter('dummy', torch.nn.Parameter(torch.zeros(1,device=device)))
    policy.config = PI05Config(device='cpu', mem_vit_enabled=mem, mem_vit_num_frames=3,
        state_action_encoding='text', dataset_camera_keys=keys,
        input_features={k: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for k in keys},
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (10,))})
    image = torch.linspace(0, 1, 3*32*32).reshape(1, 3, 32, 32)
    batch = {keys[0]: image.repeat(1, 3, 1, 1, 1) if mem else image,
        keys[1]: (1-image).repeat(1, 3, 1, 1, 1) if mem else 1-image,
        OBS_STATE: torch.zeros(1,1,10), OBS_LANGUAGE_TOKENS: torch.ones(1,10,dtype=torch.long),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1,10,dtype=torch.bool)}
    if mem:
        batch[keys[0]+'_is_pad'] = batch[keys[1]+'_is_pad'] = torch.tensor([[True, False, False]])
    window, _, mask = policy._mem_vit_window_plan(batch, randomize=False, preserve_input_window=True)
    expected = policy._preprocess_images(batch, mem_vit_window_num_frames=window, mem_vit_memory_mask=mask)
    prepared = policy.prepare_image_inputs(batch)
    for left, right in zip(expected, prepared, strict=True):
        for a, b in zip(left, right, strict=True):
            if a is None:
                assert b is None
            else:
                torch.testing.assert_close(a.cpu(), b, atol=2e-6 if device=='cuda' else 0, rtol=0)
    policy.model = SimpleNamespace(sample_actions=Mock(return_value=torch.zeros(1,50,32)))
    policy.eval()
    policy._preprocess_images = Mock(side_effect=AssertionError('must not repeat preprocessing'))
    policy.predict_action_chunk_in_eval(batch, prepared_images=prepared)
    forwarded = policy.model.sample_actions.call_args
    assert 'prepared_images' not in forwarded.kwargs
    if mem:
        assert forwarded.kwargs['image_memory_masks'][0].tolist() == [[False, True, True]]


@pytest.mark.parametrize('sequence,source,offset', [(187,768,8),(188,776,8),(189,781,5),(190,785,4)])
def test_rtc_uses_explicit_runtime_reference_not_stale_execution_cursor(sequence,source,offset):
    from threading import Lock
    from lerobot.scripts.pi05_vla_server import AsyncRTCPolicy
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    engine = AsyncRTCPolicy.__new__(AsyncRTCPolicy)
    engine.chunk_scheduling_mode = 'RTC'
    engine.rtc_config = RTCConfig(mode='inference', execution_horizon=25)
    engine._records_lock = Lock()
    engine.device = torch.device('cpu')
    engine.b2_action_representation, engine.z1_action_representation = 'velocity', 'ee_delta'
    previous = SimpleNamespace(sequence=sequence-1, source_step=source-offset, control_epoch=7,
        original=torch.arange(150, dtype=torch.float32).reshape(50,3))
    engine._generated_reference = previous
    engine._latest_record = SimpleNamespace(sequence=sequence,control_epoch=7,source_step=source,
        original=torch.full((50,3),999.))
    engine._records = {sequence-1:previous,sequence-3: SimpleNamespace(original=torch.full((50,3), -100.))}
    engine.recorder = SimpleNamespace(event=Mock())
    packet = SimpleNamespace(sim_step=source, control_epoch=7, active_sequence=sequence-3, active_index=99,
        rtc_reference_sequence=sequence-1,rtc_reference_offset=offset)
    torch.testing.assert_close(engine._previous_prefix(packet), previous.original[offset:])
    event = engine.recorder.event.call_args.kwargs
    assert event['reference_sequence'] == sequence-1 and event['reference_offset'] == offset
    packet.control_epoch = 8
    with pytest.raises(ValueError,match='execution epoch'):
        engine._previous_prefix(packet)
    packet.control_epoch, packet.sim_step = 7, previous.source_step-1
    with pytest.raises(ValueError, match='offset disagrees'):
        engine._previous_prefix(packet)

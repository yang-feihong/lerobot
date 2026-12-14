from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock, current_thread
from types import SimpleNamespace

import pytest
import torch

from lerobot.scripts.batch_inference import BatchInference, concatenate
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.configs import RTCAttentionSchedule


@dataclass
class Ready:
    state: torch.Tensor
    mask: torch.Tensor


class Policy:
    config = SimpleNamespace(chunk_size=6)

    def __init__(self):
        self.calls = []

    def predict_action_chunk_raw_in_eval(self, batch, **kwargs):
        self.calls.append(kwargs)
        ready = kwargs['prepared_images']
        value = ready.state + kwargs.get('noise', 0)
        return value, {'test': value * 2}


@pytest.mark.parametrize('mode', ['SYNC', 'RTC'])
def test_one_real_call_for_multiple_rows_and_split_owned(mode):
    policy = Policy()
    owner = SimpleNamespace(policy=policy, rtc_config=SimpleNamespace(enabled=True),
                            _model_lock=Lock(), device=torch.device('cpu'))
    broker = BatchInference(owner, wait_seconds=.05)
    def infer(i):
        options = dict(prepared_images=Ready(torch.full((1, 6, 3), float(i)), torch.ones(1, 6)),
                       noise=torch.ones(1, 6, 3))
        if mode == 'RTC':
            options.update(inference_delay=i, execution_horizon=i+1 if i else 0,
                           prev_chunk_left_over=torch.full((6-i, 3), float(i)) if i else None)
        return broker.predict({}, options, mode)
    try:
        with ThreadPoolExecutor(4) as executor:
            results = list(executor.map(infer, range(4)))
        assert len(policy.calls) == 1
        assert broker.largest_batch == 4
        for i, result in enumerate(results):
            torch.testing.assert_close(result[0], torch.full((1, 6, 3), float(i+1)))
            torch.testing.assert_close(result[1]['test'], result[0]*2)
        with torch.inference_mode():
            results[0][0].fill_(-100)
        assert results[1][0].min() == 2
        if mode == 'RTC':
            order = policy.calls[0]['prepared_images'].state[:, 0, 0].long().tolist()
            assert policy.calls[0]['inference_delay'].tolist() == order
            assert policy.calls[0]['execution_horizon'].tolist() == [i+1 if i else 0 for i in order]
            assert policy.calls[0]['prev_chunk_left_over'][order.index(0)].count_nonzero() == 0
    finally:
        broker.close()


@pytest.mark.parametrize('schedule', list(RTCAttentionSchedule))
def test_per_row_rtc_matches_scalar(schedule):
    processor = RTCProcessor(RTCConfig(prefix_attention_schedule=schedule))
    starts, ends = [0, 1, 0, 3], [0, 4, 5, 3]
    result = processor.get_prefix_weights(torch.tensor(starts), torch.tensor(ends), 6)
    for i, (start, end) in enumerate(zip(starts, ends)):
        torch.testing.assert_close(result[i], processor.get_prefix_weights(start, end, 6))
    x = torch.randn(4, 6, 3)
    prefix = torch.randn_like(x)
    kwargs = dict(time=.5, original_denoise_step_partial=lambda value: value*.1)
    batch = processor.denoise_step(x, prefix, torch.tensor(starts), execution_horizon=torch.tensor(ends), **kwargs)
    for i in range(4):
        scalar = processor.denoise_step(x[i], prefix[i], starts[i], execution_horizon=ends[i], **kwargs)
        torch.testing.assert_close(batch[i], scalar)


def test_malformed_layout_rejected():
    with pytest.raises(ValueError):
        concatenate([torch.ones(1, 2), torch.ones(2, 2)])


def test_oom_is_reported_without_retry_or_changing_validated_batch_size():
    class SmallPolicy(Policy):
        attempts = 0
        def predict_action_chunk_raw_in_eval(self, batch, **kwargs):
            self.attempts += 1
            if len(kwargs['prepared_images'].state) > 1:
                raise torch.cuda.OutOfMemoryError('test capacity')
            return super().predict_action_chunk_raw_in_eval(batch, **kwargs)
    owner = SimpleNamespace(policy=SmallPolicy(), rtc_config=SimpleNamespace(enabled=False),
                            _model_lock=Lock(), device=torch.device('cpu'))
    broker = BatchInference(owner, wait_seconds=.05)
    try:
        with ThreadPoolExecutor(2) as executor:
            futures = [executor.submit(broker.predict, {},
                dict(prepared_images=Ready(torch.full((1, 6, 3), float(i)), torch.ones(1, 6))), 'RTC')
                for i in range(2)]
            for future in futures:
                with pytest.raises(torch.cuda.OutOfMemoryError, match='test capacity'):
                    future.result()
        assert broker.max_batch_size == 4
        assert not owner.policy.calls
        assert owner.policy.attempts == 1
        assert not owner.rtc_config.enabled
    finally:
        broker.close()


def test_production_executor_keeps_cuda_owner_thread():
    policy = Policy()
    threads = []
    original = policy.predict_action_chunk_raw_in_eval
    def predict(*args, **kwargs):
        threads.append(current_thread())
        return original(*args, **kwargs)
    policy.predict_action_chunk_raw_in_eval = predict
    owner = SimpleNamespace(policy=policy, rtc_config=SimpleNamespace(enabled=False),
        _worker=current_thread(), _model_lock=Lock(), device=torch.device('cpu'))
    broker = BatchInference(owner, external_worker=True)
    try:
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(broker.predict, {},
                dict(prepared_images=Ready(torch.ones(1,6,3), torch.ones(1,6))), 'SYNC')
            assert broker.run_once(timeout=2)
            assert future.result()[0].shape == (1,6,3)
        assert threads == [owner._worker]
        assert broker.thread is owner._worker
    finally:
        broker.close()

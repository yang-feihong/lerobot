from threading import current_thread
from types import SimpleNamespace as NS

import torch

from lerobot.scripts.pi05_sampling import prepare_flow_noise
from lerobot.scripts.pi05_apxinf import ApxInfPreparedPolicy
from test_engine_output_pipeline import engine, packet, wait_record


def test_seeded_native_noise_preserves_rng_state_and_owns_storage():
    p = ApxInfPreparedPolicy()
    p.config = NS(chunk_size=50,max_action_dim=32)
    state = torch.random.get_rng_state()
    first = p.prepare_inference_noise(seed=23)
    second = p.prepare_inference_noise(seed=23)
    expected = torch.randn(1,50,32,generator=torch.Generator().manual_seed(23))
    assert torch.equal(first,expected) and torch.equal(second,expected)
    assert torch.equal(torch.random.get_rng_state(),state)
    assert first.data_ptr() != second.data_ptr()


def test_noise_preparation_calls_existing_sampler_with_declared_geometry():
    calls = []
    def sample(shape,device):
        calls.append((shape,device))
        return torch.ones(shape,device=device)
    config = NS(chunk_size=17,max_action_dim=37)
    result = prepare_flow_noise(config,'cpu',sample=sample)
    assert calls == [((1,17,37),'cpu')]
    assert result.shape == (1,17,37) and result.eq(1).all()


def test_model_receives_source_owned_noise_without_drawing_again():
    p = engine()
    predict = p.policy.predict_action_chunk_in_eval
    calls = []
    class Policy:
        config = NS(chunk_size=50,max_action_dim=32)
        def prepare_inference_noise(self,*,seed=None):
            assert current_thread().name == 'pi05-input-preparation'
            value = prepare_flow_noise(self.config,'cpu',seed=seed)
            calls.append(value)
            return value
        def predict_action_chunk_in_eval(self,batch,**kwargs):
            assert current_thread().name == 'actual-model-thread'
            assert kwargs['noise'] is calls[-1]
            return predict(batch,**kwargs)
    p.policy = Policy()
    try:
        source = packet(1)
        source.diagnostic_flow_seed = 23
        p.submit(source)
        wait_record(p,1)
        assert len(calls) == 1
        torch.testing.assert_close(calls[0],torch.randn(1,50,32,generator=torch.Generator().manual_seed(23)),rtol=0,atol=0)
    finally:
        p.stop()

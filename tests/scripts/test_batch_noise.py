from types import SimpleNamespace

import torch

from lerobot.scripts.pi05_sampling import prepare_flow_noise


def test_preparation_never_advances_cuda_generator():
    calls = []
    def sample(shape, device):
        calls.append(device)
        return torch.randn(shape, device=device)
    result = prepare_flow_noise(SimpleNamespace(chunk_size=50, max_action_dim=32), 'cpu', sample=sample)
    assert calls == ['cpu']
    assert result.shape == (1, 50, 32) and torch.isfinite(result).all()


def test_deterministic_source_noise_retains_seed():
    config = SimpleNamespace(chunk_size=50, max_action_dim=32)
    first = prepare_flow_noise(config, 'cpu', seed=123)
    second = prepare_flow_noise(config, 'cpu', seed=123)
    torch.testing.assert_close(first, second)

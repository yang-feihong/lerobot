"""Source-owned flow noise shared by local and native inference preparation."""
import torch


def prepare_flow_noise(config, device, *, seed=None, sample=None):
    shape = (1, int(config.chunk_size), int(config.max_action_dim))
    if seed is not None:
        generator = torch.Generator(device='cpu').manual_seed(seed)
        return torch.randn(shape, generator=generator, dtype=torch.float32, device='cpu').to(device)
    if sample is not None:
        # Preparation overlaps CUDA Graph capture on the model thread. The
        # default CUDA RNG cannot advance on that other thread during capture.
        return sample(shape, 'cpu').to(device)
    return torch.randn(shape, dtype=torch.float32, device='cpu').to(device)

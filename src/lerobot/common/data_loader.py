"""Keep CPU data workers separate from trainer-owned CUDA resources."""


def training_worker_context(device_type: str, num_workers: int) -> str | None:
    # Training loaders start iterating after model/device and telemetry setup.
    # fork would inherit driver descriptors and writer locks from that process.
    # Spawn fresh CPU workers instead; never specify a context with zero workers.
    return "spawn" if device_type == "cuda" and num_workers > 0 else None

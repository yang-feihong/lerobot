"""Feedback history sampling for both loss splits; command anchors remain untouched."""

from dataclasses import dataclass
from random import Random

import torch

from .temporal_history import RandomHistorySamplingConfig
from lerobot.utils.constants import STATE_TIMES as STATE_TIMES  # public batch-key re-export


@dataclass(frozen=True)
class StateHistorySamplingConfig:
    clock: RandomHistorySamplingConfig

    def sample(self, rng: Random, *, max_history_frames: int | None):
        # Never query an invalid physical component. Episode startup may still
        # contain padding, as with deterministic sampling.
        if max_history_frames is not None and max_history_frames < self.clock.minimum_span_frames:
            raise ValueError("State history crosses an invalid physical component")
        offsets = self.clock.sample_delta_indices(rng, max_history_frames=max_history_frames)
        visible = rng.randint(1, len(offsets))
        state_pad = torch.arange(len(offsets)) < len(offsets) - visible
        return offsets, state_pad


def resolve_state_history_sampling(config, meta, *, seed):
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    if not isinstance(config, PI05Config) or not config.state_history_augmentation:
        return None
    interval = config.state_history_frame_interval_seconds
    return StateHistorySamplingConfig(
        clock=RandomHistorySamplingConfig(
            keys=("observation.state",),
            num_frames=config.state_num_frames,
            fps=meta.fps,
            nominal_interval_seconds=interval,
            global_interval_std_seconds=interval * 0.25,
            local_interval_std_seconds=interval * 0.125,
            min_interval_seconds=max(1 / meta.fps, interval * 0.5),
            max_interval_seconds=interval * 2,
            seed=0 if seed is None else seed,
        ),
    )

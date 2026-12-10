from random import Random
from types import SimpleNamespace

import pytest
import torch

from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.datasets.state_history_sampling import STATE_TIMES, StateHistorySamplingConfig
from lerobot.datasets.temporal_history import RandomHistorySamplingConfig
from lerobot.policies.pi05.action_history import action_history_schema, command_reference_anchor
from lerobot.policies.pi05.command_memory import reference_command_memory
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, PI05Pytorch, _mem_temporal_pos_emb


def clock():
    return StateHistorySamplingConfig(
        RandomHistorySamplingConfig(
            ("observation.state",),
            13,
            50,
            0.04,
            0.01,
            0.005,
            0.02,
            0.08,
            seed=7,
        )
    )


def test_state_clock_randomizes_frequency_and_suffix_reproducibly():
    sampling = clock()
    rng = Random(23)
    samples = [sampling.sample(rng, max_history_frames=None) for _ in range(512)]
    repeated = sampling.sample(Random(23), max_history_frames=None)
    assert samples[0][0] == repeated[0]
    assert torch.equal(samples[0][1], repeated[1])
    assert {int((~pad).sum()) for _, pad in samples} == set(range(1, 14))
    gaps = {b - a for offsets, _ in samples for a, b in zip(offsets, offsets[1:], strict=False)}
    assert len(gaps) > 1 and min(gaps) >= 1 and max(gaps) <= 4
    assert all(offsets[-1] == 0 and not pad[-1] for offsets, pad in samples)


def test_random_state_queries_never_change_command_anchor_or_future_supervision():
    reader = DatasetReader.__new__(DatasetReader)
    reader._meta = SimpleNamespace(episodes={0: {"dataset_from_index": 0, "dataset_to_index": 1000}})
    reader._valid_frame_ranges = reader._semantic_catalog = reader._random_history_sampling = None
    reader._state_history_sampling = clock()
    reader._state_history_rng = Random(8)
    commands = list(range(-24, 0, 2)) + list(range(51))
    reader.delta_indices = {"observation.state": list(range(-24, 1, 2)), "action": commands}
    seen = set()
    for _ in range(64):
        queries, metadata = reader._get_query_indices(150, 0)
        seen.add(tuple(queries["observation.state"]))
        assert queries["action"] == [150 + offset for offset in commands]
        assert not metadata["action_is_pad"].any()
        assert metadata[STATE_TIMES].tolist() == pytest.approx(
            [(index - 150) / 50 for index in queries["observation.state"]]
        )
    assert len(seen) > 1


def test_single_token_is_exactly_the_supervision_anchor_even_when_latest_ee_is_invalid():
    history = torch.arange(3 * 12 * 10, dtype=torch.float32).reshape(3, 12, 10)
    known = torch.ones(3, 12, dtype=torch.bool)
    known[2] = False
    ee_valid = known.clone()
    ee_valid[0, 5:] = False
    ee_valid[1] = False
    with pytest.raises(ValueError, match='exactly one token'):
        reference_command_memory(history, known, ee_valid)
    with pytest.raises(ValueError, match='must be valid'):
        reference_command_memory(history[:,-1:],known[:,-1:],ee_valid[:,-1:])


def test_actual_sample_times_drive_temporal_encoding_and_nominal_grid_matches_deployment():
    nominal = torch.arange(-12, 1) * 0.04
    fixed = _mem_temporal_pos_emb(13, 24, "cpu", torch.float32, step_scale=0.04)
    timed = _mem_temporal_pos_emb(
        13, 24, "cpu", torch.float32, time_offsets=torch.stack((nominal, nominal * 2))
    )
    torch.testing.assert_close(timed[0], fixed)
    assert not torch.equal(timed[0, :-1], timed[1, :-1])
    assert not timed[:, -1].any()


def test_policy_selection_and_projection_only_expose_the_reference_token():
    policy = PI05Policy.__new__(PI05Policy)
    policy.config = PI05Config(device="cpu", state_action_encoding="continuous", action_history_enabled=True)
    names = action_history_schema(policy.config)[0]
    ee_columns = [i for i, name in enumerate(names) if name.startswith("height_invariant_ee_")]
    history = torch.randn(2, 12, len(names))
    feature_pad = torch.zeros_like(history, dtype=torch.bool)
    feature_pad[:, 4:, ee_columns] = True
    batch = {"observation.action_history_feature_is_pad": feature_pad}
    selected, mask = policy._select_command_memory(batch, history, torch.ones(2, 12, dtype=torch.bool))
    assert selected is history
    model = PI05Pytorch.__new__(PI05Pytorch)
    torch.nn.Module.__init__(model)
    model.config = policy.config
    model.gradient_checkpointing_enabled = False
    model.action_memory_proj = torch.nn.Linear(policy.config.max_action_history_dim, 24)
    assert model.embed_action_memory(selected, mask).shape == (2, 12, 24)

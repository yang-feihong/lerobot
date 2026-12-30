"""Loss validation shares training's sampler and input distribution, not its optimizer."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.scripts import lerobot_train as train
from tests.datasets.test_stage_entry_lookback import fixture


def test_eval_quotas_bind_intents_and_preserve_sampler_and_global_rng():
    sampler = EpisodeAwareSampler(
        [0, 8], [8, 20], shuffle=True, seed=17,
        eligible_frame_indices=np.arange(20),
        sampling_group_frame_indices=[np.arange(8), np.arange(8, 20)],
        sampling_group_weights=[2, 3], sampling_group_labels=["open", "enter"],
        absolute_to_relative_idx={i: i + 100 for i in range(20)},
    )
    before, rng = sampler.state_dict(), torch.get_rng_state().clone()
    selected = sampler.fixed_eval_indices(512, seed=71)
    assert len(selected) == 512
    assert Counter(intent for _, intent in selected) == {"open": 205, "enter": 307}
    assert all((100 <= index < 108) == (intent == "open") for index, intent in selected)
    assert selected == sampler.fixed_eval_indices(512, seed=71)
    assert sampler.state_dict() == before
    assert torch.equal(torch.get_rng_state(), rng)


def test_eval_weighted_frames_and_small_caps_do_not_restore_zero_weight_starts():
    sampler = EpisodeAwareSampler(
        [0], [5], shuffle=True, eligible_frame_indices=np.arange(5),
        sampling_group_frame_indices=[np.array([0, 1]), np.array([2, 3, 4])],
        sampling_group_weights=[0.001, 0.999], sampling_group_labels=["rare", "common"],
        sampling_group_frame_weights=[np.array([1., 3.]), np.array([1., 2., 3.])],
    )
    assert len(sampler.fixed_eval_indices(1)) == 1
    static = EpisodeAwareSampler(
        [0], [5], shuffle=True, interior_static_frame_indices=[0, 1, 2],
        terminal_static_frame_indices=[4], interior_static_weight=0., terminal_static_weight=2.,
    )
    assert set(static.fixed_eval_indices(200)) <= {3, 4}
    assert len(static.fixed_eval_indices()) == len(static)
    with pytest.raises(ValueError, match="non-negative"):
        static.fixed_eval_indices(-1)


def test_eval_source_and_motion_priority_distributions_are_preserved():
    sampler = EpisodeAwareSampler(
        [0, 10], [10, 20], shuffle=True,
        source_episode_indices=[[0], [1]], source_weights=[2., 3.],
        priority_frame_indices=[0, 10], priority_fraction=0.5,
    )
    selected = sampler.fixed_eval_indices(100, seed=21)
    assert sum(index < 10 for index in selected) == 40
    assert sum(index in {0, 10} for index in selected) >= 50


def test_missing_automatic_domain_does_not_silently_change_validation_target():
    expected = SimpleNamespace(names=["open/simulation", "open/real"], group_weights=[.75, .25])
    heldout_missing = SimpleNamespace(names=["open/real"], group_weights=[1.])
    with pytest.raises(ValueError, match="Held-out recordings cannot represent"):
        train.validate_loss_sampling_groups(expected, heldout_missing)
    train.validate_loss_sampling_groups(expected, expected)
    train.validate_loss_sampling_groups(None, None)


def test_relation_builder_applies_configured_domains_to_heldout_frames():
    catalog, dataset, matrix, phase, _ = fixture()
    catalog = replace(
        catalog, episodes={0: catalog.episodes[0], 1: catalog.episodes[0]},
        segments={0: catalog.segments[0], 1: catalog.segments[0]},
        episode_domains={0: "simulation", 1: "real"},
    )
    dataset.episodes = [0, 1]
    dataset.meta.total_episodes = 2
    dataset.meta.episodes = EpisodeRows({
        0: {"dataset_from_index": 0, "dataset_to_index": 8},
        1: {"dataset_from_index": 8, "dataset_to_index": 16},
    })
    dataset.absolute_to_relative_idx = None
    cfg = SimpleNamespace(
        dataset=SimpleNamespace(
            semantic_state_instruction_matrix=matrix, semantic_phases=[phase],
            semantic_phase_weights={phase: 1.}, semantic_source_weights={},
            semantic_domain_weights={"simulation": 2., "real": 3.},
            semantic_instruction_domain_weights={},
        ),
        static_horizon_sampling=SimpleNamespace(enabled=False),
        motion_balanced_sampling=SimpleNamespace(enabled=False),
        dataset_mixture_sampling=SimpleNamespace(enabled=False),
        trainable_config=SimpleNamespace(drop_n_last_frames=0), seed=3,
    )
    plan = train.make_semantic_relation_sampling(cfg, dataset, catalog, is_main_process=True)
    sampler, _ = train.make_offline_sampler(cfg, dataset, catalog, plan, None, is_main_process=True)
    chosen = sampler.fixed_eval_indices(512)
    assert sum(index < 8 for index, _ in chosen) == 205
    assert sum(index >= 8 for index, _ in chosen) == 307
    dataset.episodes = [0]
    with pytest.raises(ValueError, match="Configured domain has no eligible samples"):
        train.make_semantic_relation_sampling(cfg, dataset, catalog, is_main_process=True)


class EpisodeRows(dict):
    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self.values()]
        return super().__getitem__(key)


def test_shared_sampler_preserves_legitimate_full_goal_overlap_between_states():
    dataset = SimpleNamespace(
        episodes=[0], absolute_to_relative_idx=None,
        meta=SimpleNamespace(episodes=EpisodeRows({0: {'dataset_from_index': 0, 'dataset_to_index': 6}})),
    )
    cfg = SimpleNamespace(
        dataset=SimpleNamespace(semantic_phases=['approach', 'handle_press']),
        dataset_mixture_sampling=SimpleNamespace(enabled=False),
        static_horizon_sampling=SimpleNamespace(enabled=False),
        motion_balanced_sampling=SimpleNamespace(enabled=False),
        trainable_config=SimpleNamespace(drop_n_last_frames=0), seed=17,
    )
    plan = SimpleNamespace(
        eligible_frames=np.arange(6), frame_groups=[np.arange(3), np.arange(2, 6)],
        frame_weights=[np.ones(3), np.ones(4)], group_weights=[.4, .6],
        names=['approach/full', 'handle_press/full'], states=['approach', 'handle_press'],
        intents=['full_episode_command', 'full_episode_command'],
    )
    for _split in ('train', 'validation'):
        sampler, _ = train.make_offline_sampler(cfg, dataset, object(), plan, None, is_main_process=True)
        assert len(sampler.fixed_eval_indices(512)) == 512
        assert sampler.sampling_group_weights.tolist() == pytest.approx([.4, .6])


def test_loss_weighting_uses_same_reduction_for_train_and_validation():
    weights = torch.tensor([1., 3.])
    policy = SimpleNamespace(forward=Mock(return_value=(torch.tensor([2., 6.]), {})))
    loss, metrics = train.compute_policy_loss(
        policy, {}, sample_weights=weights, weight_stats={"mean": 2.}, training_inputs=True
    )
    assert loss.item() == pytest.approx(5., abs=1e-5)
    assert metrics == {"sample_weight_mean": 2.}
    policy.forward.assert_called_once_with({}, reduction="none", training_inputs=True)


@pytest.mark.parametrize("predecessor,phase,namespace", [
    ("approach", "handle_press", "push_door"),
    ("approach", "handle_press", "pull_door"),
    ("object_approach", "external_object_grasp", "external_grasp"),
])
def test_both_splits_apply_same_lookback_and_relation_policy(predecessor, phase, namespace):
    catalog, dataset, matrix, phase, intent = fixture(predecessor, phase, namespace)
    dataset.meta.episodes = EpisodeRows(dataset.meta.episodes)
    dataset.reader._random_history_sampling = None
    dataset.reader.delta_indices = {"action": [0, 1]}
    dataset.reader.set_valid_frame_ranges = lambda *a, **kw: None
    dataset.absolute_to_relative_idx = None
    cfg = SimpleNamespace(
        dataset=SimpleNamespace(
            semantic_state_instruction_matrix=matrix, semantic_phases=[phase],
            semantic_phase_weights={phase: 1.}, semantic_source_weights={},
            semantic_domain_weights={"simulation": 1.}, semantic_instruction_domain_weights={},
            semantic_exclude_incomplete_static_starts=False,
            semantic_view_kind_weights={},
        ),
        static_horizon_sampling=SimpleNamespace(enabled=False),
        motion_balanced_sampling=SimpleNamespace(enabled=False),
        dataset_mixture_sampling=SimpleNamespace(enabled=False),
        trainable_config=SimpleNamespace(drop_n_last_frames=0), seed=10,
    )
    plans = []
    for _split in ("train", "validation"):
        indexed = train.prepare_semantic_sampling_catalog(catalog, dataset, cfg)
        plan = train.make_semantic_relation_sampling(cfg, dataset, indexed, is_main_process=True)
        sampler, _ = train.make_offline_sampler(cfg, dataset, indexed, plan, None, is_main_process=True)
        plans.append(sampler.fixed_eval_indices(30))
        assert indexed.stage_entry_starts == {(0, phase): 1}
        assert plan.eligible_frames.tolist() == list(range(1, 8))
        assert any(index < 4 for index, _ in plans[-1])
        assert {label for _, label in plans[-1]} == {intent}
        physical = train._physical_eval_groups(
            {"episode_index": torch.tensor([0]), "frame_index": torch.tensor([1])},
            semantic_views=indexed, episode_semantic_lookup=None, semantic_names=(),
        )
        assert physical == [namespace + "::" + predecessor]
    assert plans[0] == plans[1]
    assert catalog.stage_entry_starts == {}  # No mutation of immutable stages/complete.


def test_prepare_catalog_applies_static_filter_to_validation_too(monkeypatch):
    calls = []
    monkeypatch.setattr(train, "with_semantic_temporal_filter", lambda c, d: c)
    monkeypatch.setattr(train, "with_incomplete_static_start_filter", lambda c, d: calls.append(d) or c)
    cfg = SimpleNamespace(dataset=SimpleNamespace(
        semantic_state_instruction_matrix={}, semantic_exclude_incomplete_static_starts=True,
        semantic_phases=["handle_press"],
    ))
    catalog = SimpleNamespace(action_supervision={})
    for split in ("train", "validation"):
        assert train.prepare_semantic_sampling_catalog(catalog, split, cfg) is catalog
    assert calls == ["train", "validation"]


def test_dataset_factory_shares_augmentation_config_but_not_split_membership(monkeypatch):
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets import ee_frame_adapter, factory
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.utils import command_reference

    cfg = TrainPipelineConfig(
        policy=PI05Config(device="cpu"),
        dataset=DatasetConfig(repo_id="test/shared", root="/unused", eval_split=0.1),
    )
    cfg.dataset.image_transforms.enable = True
    cfg.dataset.use_imagenet_stats = False
    full = SimpleNamespace(episodes=[0, 1], num_episodes=2, root="/unused", meta=object())
    monkeypatch.setattr(factory, "make_dataset", lambda _: full)
    monkeypatch.setattr(factory, "load_recording_ids", lambda *a: {0: "a", 1: "b"})
    monkeypatch.setattr(factory, "split_episode_indices", lambda **kw: ([0], [1]))
    monkeypatch.setattr(factory, "resolve_delta_timestamps", lambda *a: {"action": [0.]})
    random_clock, state_clock, transforms = object(), object(), object()
    monkeypatch.setattr(factory, "resolve_random_history_sampling", lambda *a, **kw: random_clock)
    monkeypatch.setattr(factory, "resolve_state_history_sampling", lambda *a, **kw: state_clock)
    monkeypatch.setattr(factory, "ImageTransforms", lambda *a: transforms)
    monkeypatch.setattr(ee_frame_adapter, "configure_dataset_ee_frame", lambda *a: None)
    monkeypatch.setattr(command_reference, "configure_command_reference", lambda *a: None)
    calls = []
    def make_dataset(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(meta=SimpleNamespace(stats={}))
    monkeypatch.setattr(factory, "LeRobotDataset", make_dataset)
    factory.make_train_eval_datasets(cfg)
    assert calls[0]["episodes"] == [0] and calls[1]["episodes"] == [1]
    assert {k: v for k, v in calls[0].items() if k != "episodes"} == {
        k: v for k, v in calls[1].items() if k != "episodes"
    }
    assert calls[1]["random_history_sampling"] is random_clock
    assert calls[1]["state_history_sampling"] is state_clock
    assert calls[1]["image_transforms"] is transforms


@pytest.mark.parametrize("training_inputs", [None, False, True])
def test_loss_forward_can_share_training_inputs_without_enabling_model_train(monkeypatch, training_inputs):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05 import modeling_pi05 as pi05
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    policy = pi05.PI05Policy.__new__(pi05.PI05Policy)
    torch.nn.Module.__init__(policy)
    policy.config = PI05Config(
        device="cpu", chunk_size=4, n_action_steps=4, max_action_dim=3,
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
        action_loss_schema="off", action_feature_names=["b2_vx", "b2_vy", "b2_omega_z"],
        state_action_encoding="continuous", action_history_enabled=False,
    )
    flags = []
    policy.model = SimpleNamespace(
        _zero_structured_discrete_channels=lambda x: x,
        sample_noise=lambda shape, device: torch.zeros(shape, device=device),
        sample_time=lambda size, device: torch.full((size,), 0.5, device=device),
        forward=Mock(return_value=torch.ones(1, 4, 3)),
    )
    def plan(*args, randomize, **kwargs):
        flags.append(randomize)
        return 1, None, None
    monkeypatch.setattr(policy, "_mem_vit_window_plan", plan)
    monkeypatch.setattr(policy, "_fixed_memory_window_plan", plan)
    monkeypatch.setattr(policy, "_preprocess_images", lambda *a, **kw: ([], [], None))
    monkeypatch.setattr(policy, "_prepare_state_history", lambda *a: None)
    def mask(images, *args, training, **kwargs):
        flags.append(training)
        return images
    monkeypatch.setattr(pi05, "mask_image_frames", mask)
    batch = {
        ACTION: torch.zeros(1, 4, 3),
        OBS_LANGUAGE_TOKENS: torch.ones(1, 2, dtype=torch.long),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 2, dtype=torch.bool),
    }
    policy.eval()
    loss, _ = policy(batch, training_inputs=training_inputs)
    assert torch.isfinite(loss)
    assert flags == [bool(training_inputs)] * 3
    assert not policy.training

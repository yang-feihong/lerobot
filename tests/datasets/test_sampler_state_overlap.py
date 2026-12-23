import numpy as np
import pytest

from lerobot.datasets.sampler import EpisodeAwareSampler


def make_sampler(states):
    return EpisodeAwareSampler(
        [0], [6], shuffle=True, seed=13,
        eligible_frame_indices=np.arange(6),
        sampling_group_frame_indices=[np.array([0, 1, 2]), np.array([2, 3, 4, 5])],
        sampling_group_weights=[2., 3.],
        sampling_group_labels=['full_episode_command', 'full_episode_command'],
        sampling_group_states=states,
    )


def test_distinct_state_lookback_overlap_keeps_groups_and_sampler_protocol():
    sampler = make_sampler(['approach', 'handle_press'])
    assert sampler.sampling_group_weights.tolist() == pytest.approx([.4, .6])
    selected = sampler.fixed_eval_indices(512, seed=4)
    assert len(selected) == 512
    assert all(intent == 'full_episode_command' for _, intent in selected)
    assert set(index for index, _ in selected) == set(range(6))
    original = list(sampler)
    sampler.load_state_dict({'epoch': 0, 'start_index': 2})
    assert list(sampler) == original[2:]


@pytest.mark.parametrize('states', [None, ['approach', 'approach']])
def test_duplicate_same_state_intent_and_legacy_duplicates_still_fail(states):
    with pytest.raises(ValueError, match='duplicate.*frame/instruction'):
        make_sampler(states)


@pytest.mark.parametrize('states', [['approach'], ['approach', ''], ['approach', None]])
def test_invalid_state_identity_fails(states):
    with pytest.raises(ValueError, match='state'):
        make_sampler(states)


def test_single_state_domain_partitions_keep_exact_original_sample_order():
    options = dict(
        shuffle=True, seed=23, eligible_frame_indices=np.arange(6),
        sampling_group_frame_indices=[np.arange(3), np.arange(3, 6)],
        sampling_group_weights=[2., 3.], sampling_group_labels=['goal_open', 'goal_open'],
    )
    legacy = EpisodeAwareSampler([0], [6], **options)
    scoped = EpisodeAwareSampler([0], [6], sampling_group_states=['handle_press'] * 2, **options)
    assert list(legacy) == list(scoped)
    assert legacy.fixed_eval_indices(512) == scoped.fixed_eval_indices(512)

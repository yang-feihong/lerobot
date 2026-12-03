import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from lerobot.datasets.factory import semantic_source_split_keys, split_episode_indices
from lerobot.datasets.semantic_views import (
    SemanticSegment,
    apply_semantic_views_to_batch,
    load_semantic_views,
    semantic_phase_sampling_groups,
    semantic_status_priors,
)
from lerobot.policies.pi05.b2_action_transform import TASK_BLOCKED_KEY
from lerobot.utils.constants import ACTION


def _catalog(tmp_path, views):
    path = tmp_path / "views.json"
    path.write_text(
        json.dumps(
            {
                "format": "lerobot.semantic_views",
                "version": 1,
                "intents": {
                    "go": {"instructions": ["Open the door.", "Push the door open."]},
                    "pass": {"instructions": ["Enter the room."]},
                },
                "episodes": {"0": {"views": views}},
            }
        )
    )
    return load_semantic_views(path)


def test_selected_episodes_are_validated_and_exposed(tmp_path):
    path = tmp_path / "selected.json"
    path.write_text(
        json.dumps(
            {
                "format": "lerobot.semantic_views",
                "version": 1,
                "selected_episodes": [3],
                "intents": {"go": {"instructions": ["Go to the door."]}},
                "episodes": {
                    "3": {
                        "views": [
                            {
                                "intent_id": "go",
                                "status": "active",
                                "action_supervision": "demonstrated",
                            }
                        ]
                    }
                },
            }
        )
    )
    assert load_semantic_views(path).selected_episodes == (3,)


def test_semantic_source_split_keys_preserve_each_physical_source(tmp_path):
    path = tmp_path / "sources.json"
    path.write_text(
        json.dumps(
            {
                "format": "lerobot.semantic_views",
                "version": 1,
                "intents": {"go": {"instructions": ["Go."]}},
                "episodes": {
                    "0": {
                        "segments": [
                            {
                                "phase": "approach",
                                "frame_start": 0,
                                "frame_stop": 5,
                                "source_group": "full_episode",
                            },
                            {
                                "phase": "handle_press",
                                "frame_start": 5,
                                "frame_stop": 9,
                                "source_group": "full_episode",
                            },
                        ],
                        "views": [
                            {
                                "intent_id": "go",
                                "frame_start": 0,
                                "frame_stop": 9,
                                "status": "active",
                                "action_supervision": "demonstrated",
                            }
                        ],
                    },
                    "1": {
                        "segments": [
                            {
                                "phase": "handle_press",
                                "frame_start": 0,
                                "frame_stop": 7,
                                "source_group": "independent_stage2",
                            }
                        ],
                        "views": [
                            {
                                "intent_id": "go",
                                "frame_start": 0,
                                "frame_stop": 7,
                                "status": "active",
                                "action_supervision": "demonstrated",
                            }
                        ],
                    },
                },
            }
        )
    )
    catalog = load_semantic_views(path)
    assert semantic_source_split_keys(catalog, [0, 1]) == {
        0: "full_episode",
        1: "independent_stage2",
    }


def test_semantic_source_split_keys_reject_mixed_source_episode(tmp_path):
    path = tmp_path / "mixed_sources.json"
    path.write_text(
        json.dumps(
            {
                "format": "lerobot.semantic_views",
                "version": 1,
                "intents": {"go": {"instructions": ["Go."]}},
                "episodes": {
                    "0": {
                        "segments": [
                            {
                                "phase": "approach",
                                "frame_start": 0,
                                "frame_stop": 5,
                                "source_group": "full_episode",
                            },
                            {
                                "phase": "handle_press",
                                "frame_start": 5,
                                "frame_stop": 9,
                                "source_group": "other",
                            },
                        ],
                        "views": [
                            {
                                "intent_id": "go",
                                "frame_start": 0,
                                "frame_stop": 9,
                                "status": "active",
                                "action_supervision": "demonstrated",
                            }
                        ],
                    }
                },
            }
        )
    )
    with pytest.raises(ValueError, match="one physical source group"):
        semantic_source_split_keys(load_semantic_views(path), [0])


def test_split_episode_indices_holds_out_each_physical_source():
    train, held_out = split_episode_indices(
        episode_indices=[0, 1, 2, 3, 4, 5],
        recording_id_by_episode={index: f"recording-{index}" for index in range(6)},
        eval_split=0.2,
    )

    assert set(train).isdisjoint(held_out)
    assert sorted(train + held_out) == list(range(6))


def _batch():
    action = torch.zeros((1, 4, 25))
    action[..., :3] = 0.4
    action[..., 3] = 0.0
    action[..., 4] = 1.0
    action[..., 14] = -1.047
    action[:, 0, 16:25] = torch.arange(9)
    action[:, 1:, 16:25] = 99.0
    action[:, 0, 5:14] = torch.arange(9) + 10
    action[:, 1:, 5:14] = 199.0
    return {
        ACTION: action,
        "episode_index": torch.tensor([0]),
        "frame_index": torch.tensor([7]),
        "index": torch.tensor([7]),
        "task": [""],
    }


def test_complete_view_materializes_hold_without_masking_action(tmp_path):
    catalog = _catalog(
        tmp_path,
        [{"intent_id": "go", "status": "complete", "action_supervision": "hold"}],
    )
    batch = _batch()
    counts = apply_semantic_views_to_batch(batch, catalog, step=3, seed=4, randomize=False)
    assert counts == {"active": 0, "complete": 1, "blocked": 0, "hold": 1}
    assert batch["task"] == ["Open the door."]
    assert torch.equal(batch[ACTION][0, :, :3], torch.zeros((4, 3)))
    assert torch.equal(batch[ACTION][0, :, 3], torch.ones(4))
    assert torch.equal(batch[ACTION][0, :, 4], torch.zeros(4))
    assert torch.equal(batch[ACTION][0, :, 16:25], torch.arange(9).repeat(4, 1))
    assert torch.equal(batch[ACTION][0, :, 5:14], (torch.arange(9) + 10).repeat(4, 1))
    assert torch.equal(batch[ACTION][0, :, 15], torch.ones(4))
    assert torch.equal(batch[TASK_BLOCKED_KEY], torch.zeros((1, 4)))


def test_completion_tail_holds_each_ee_source_independently():
    from lerobot.datasets.semantic_views import _hold_action_tail

    action = _batch()[ACTION][0]
    action[1, 5:14] = 7.0
    action[1, 16:25] = 8.0
    before = action.clone()
    held = _hold_action_tail(action, 2)
    torch.testing.assert_close(held[:2], before[:2])
    torch.testing.assert_close(held[2:, 5:14], torch.full((2, 9), 7.0))
    torch.testing.assert_close(held[2:, 16:25], torch.full((2, 9), 8.0))
    torch.testing.assert_close(action, before)


def test_blocked_and_complete_are_mutually_exclusive(tmp_path):
    catalog = _catalog(
        tmp_path,
        [{"intent_id": "pass", "status": "blocked", "action_supervision": "hold"}],
    )
    batch = _batch()
    apply_semantic_views_to_batch(batch, catalog, step=0, seed=0, randomize=False)
    assert torch.equal(batch[ACTION][0, :, 15], torch.zeros(4))
    assert torch.equal(batch[TASK_BLOCKED_KEY], torch.ones((1, 4)))


def test_active_primary_preserves_recorded_actions(tmp_path):
    catalog = _catalog(
        tmp_path,
        [
            {
                "intent_id": "go",
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_source": "recorded",
            }
        ],
    )
    batch = _batch()
    expected = batch[ACTION].clone()
    apply_semantic_views_to_batch(batch, catalog, step=0, seed=0, randomize=False)
    assert torch.equal(batch[ACTION], expected)


def test_rejects_non_hold_counterfactual(tmp_path):
    with pytest.raises(ValueError, match="must use deterministic hold"):
        _catalog(
            tmp_path,
            [{"intent_id": "go", "status": "blocked", "action_supervision": "demonstrated"}],
        )


@pytest.mark.parametrize("source", ["physical_stage_tail", "last_stage_base_motion_end", "final_arm_inactive_tail", "last_base_motion_ended"])
def test_physical_stage_tail_uses_explicit_boundary_not_recorded_column(tmp_path, source):
    view = {"intent_id": "go", "status": "active", "action_supervision": "demonstrated",
            "frame_start": 0, "frame_stop": 10, "completion_frame": 2,
            "completion_source": source}
    catalog = _catalog(tmp_path, [view])
    batch = _batch()
    batch["frame_index"][:] = 0
    batch[ACTION][..., 15] = 1.0  # contradictory legacy episode-global column
    apply_semantic_views_to_batch(batch, catalog, step=0, seed=0, randomize=False)
    assert batch[ACTION][0, :, 15].tolist() == [0.0, 0.0, 1.0, 1.0]
    del view["completion_frame"]
    with pytest.raises(ValueError, match="explicit completion_frame"):
        _catalog(tmp_path, [view])


@pytest.mark.parametrize("composite", ["full_episode_command", "full_episode_approach_grasp"])
def test_composed_goal_boundary_is_not_a_physical_stage(tmp_path, composite):
    catalog = _catalog(tmp_path, [{"intent_id": "go", "status": "active",
                                   "action_supervision": "demonstrated"}])
    phases = {
        name: {"selected": True, "frame_start": start, "frame_stop": stop,
               "source_group": "recording"}
        for name, start, stop in [("object_approach", 0, 10),
                                  ("external_object_grasp", 10, 20), (composite, 0, 20)]
    }
    (tmp_path / "stage_boundaries.json").write_text(json.dumps({"episodes": {"0": {"phases": phases}}}))
    loaded = load_semantic_views(catalog.path)
    assert [part.phase for part in loaded.physical_segments[0]] == [
        "object_approach", "external_object_grasp"]


def test_status_priors_follow_view_probability_not_language_count(tmp_path):
    catalog = _catalog(
        tmp_path,
        [
            {"intent_id": "go", "status": "active", "action_supervision": "demonstrated"},
            {"intent_id": "pass", "status": "blocked", "action_supervision": "hold", "weight": 3},
        ],
    )
    assert semantic_status_priors(catalog, {0: 5}) == {
        "task_complete": 0.0,
        "task_blocked": 0.75,
    }


def test_explicit_view_kind_mapping_is_an_allowlist(tmp_path):
    catalog = _catalog(
        tmp_path,
        [
            {
                "intent_id": "pass",
                "status": "blocked",
                "action_supervision": "hold",
                "view_kind": "blocked_counterfactual",
            },
            {
                "intent_id": "go",
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_source": "recorded",
                "view_kind": "primary",
            },
        ],
    )
    batch = _batch()
    expected = batch[ACTION].clone()
    counts = apply_semantic_views_to_batch(
        batch,
        catalog,
        step=0,
        seed=0,
        randomize=False,
        view_kind_weights={"primary": 1.0},
    )
    assert counts == {"active": 1, "complete": 0, "blocked": 0, "hold": 0}
    assert batch["task"] == ["Open the door."]
    assert torch.equal(batch[ACTION], expected)
    assert semantic_status_priors(
        catalog,
        {0: 5},
        view_kind_weights={"primary": 1.0},
    ) == {"task_complete": 0.0, "task_blocked": 0.0}


def test_state_instruction_matrix_selects_exact_relation_not_view_kind(tmp_path):
    catalog = _catalog(
        tmp_path,
        [
            {
                "intent_id": "go",
                "status": "blocked",
                "action_supervision": "hold",
                "view_kind": "primary",
            },
            {
                "intent_id": "pass",
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_frame": 10,
                "view_kind": "compatible_goal",
            },
        ],
    )
    catalog = replace(
        catalog,
        segments={0: (SemanticSegment("approach", 0, 10, "full_episode"),)},
    )
    matrix = {
        "approach": {
            "pass": {
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_boundary": "state_end",
            }
        }
    }
    batch = _batch()
    expected = batch[ACTION].clone()
    counts = apply_semantic_views_to_batch(
        batch,
        catalog,
        step=0,
        seed=0,
        randomize=True,
        state_instruction_matrix=matrix,
    )
    assert counts == {"active": 1, "complete": 0, "blocked": 0, "hold": 0}
    assert batch["task"] == ["Enter the room."]
    assert torch.equal(batch[ACTION][0, :3], expected[0, :3])
    assert batch[ACTION][0, :, 15].tolist() == [0.0, 0.0, 0.0, 1.0]


def test_state_instruction_matrix_randomizes_across_multiple_goal_relations(tmp_path):
    catalog = _catalog(
        tmp_path,
        [
            {
                "intent_id": "go",
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_frame": 10,
            },
            {
                "intent_id": "pass",
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_frame": 20,
            },
        ],
    )
    catalog = replace(
        catalog,
        segments={0: (SemanticSegment("approach", 0, 10, "full_episode"),)},
    )
    matrix = {
        "approach": {
            "go": {
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_boundary": "state_end",
            },
            "pass": {
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_boundary": "future_goal_end",
            },
        }
    }
    observed = set()
    for step in range(32):
        batch = _batch()
        apply_semantic_views_to_batch(
            batch,
            catalog,
            step=step,
            seed=0,
            randomize=True,
            state_instruction_matrix=matrix,
        )
        observed.add(batch["task"][0])
    assert observed == {"Open the door.", "Push the door open.", "Enter the room."}


def test_goal_end_relation_accepts_completion_inside_state_and_holds_completed_chunk(tmp_path):
    catalog = _catalog(
        tmp_path,
        [
            {
                "intent_id": "pass",
                "status": "active",
                "action_supervision": "demonstrated",
                "frame_start": 0,
                "frame_stop": 10,
                "completion_frame": 6,
            }
        ],
    )
    catalog = replace(
        catalog,
        segments={0: (SemanticSegment("handle_press", 0, 10, "independent_stage2"),)},
    )
    matrix = {
        "handle_press": {
            "pass": {
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_boundary": "goal_end",
            }
        }
    }
    batch = _batch()
    batch["frame_index"] = torch.tensor([7])
    batch[ACTION][0, :, :3] = 0.4
    apply_semantic_views_to_batch(
        batch,
        catalog,
        step=0,
        seed=0,
        randomize=False,
        state_instruction_matrix=matrix,
    )
    assert batch[ACTION][0, :, 15].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert torch.equal(batch[ACTION][0, :, :3], torch.zeros_like(batch[ACTION][0, :, :3]))


@pytest.mark.parametrize(
    "frame,expected_complete", [(3, [0, 0, 0, 0]), (8, [0, 0, 0, 0]), (12, [0, 1, 1, 1]), (13, [1, 1, 1, 1])]
)
def test_full_episode_command_uses_entry_boundary_in_every_state(tmp_path, frame, expected_complete):
    catalog = _catalog(
        tmp_path,
        [
            {
                "intent_id": "pass",
                "status": "active",
                "action_supervision": "demonstrated",
                "frame_start": 0,
                "frame_stop": 15,
                "completion_frame": 13,
            }
        ],
    )
    view = replace(
        catalog.episodes[0][0],
        canonical_intent="full_episode_command",
        instructions=("Open the door and enter the room.",),
    )
    catalog = replace(
        catalog,
        episodes={0: (view,)},
        segments={
            0: (
                SemanticSegment("approach", 0, 5),
                SemanticSegment("handle_press", 5, 10),
                SemanticSegment("traversal", 10, 15),
            )
        },
    )
    preset = json.loads(
        (Path(__file__).resolve().parents[2] / "training_plan/semantic_training_presets.json").read_text()
    )
    matrix = preset["presets"]["three_goal_plus_full"]["state_instruction_matrix"]
    batch = _batch()
    batch["frame_index"] = torch.tensor([frame])
    batch[ACTION][0, :, :3] = 0.4
    apply_semantic_views_to_batch(
        batch, catalog, step=0, seed=0, randomize=False, state_instruction_matrix=matrix
    )
    assert batch["task"] == ["Open the door and enter the room."]
    assert batch[ACTION][0, :, 15].tolist() == expected_complete
    for index, complete in enumerate(expected_complete):
        expected = torch.zeros(3) if complete else torch.full((3,), 0.4)
        assert torch.equal(batch[ACTION][0, index, :3], expected)


def test_status_priors_include_active_view_completion_suffix(tmp_path):
    catalog = _catalog(
        tmp_path,
        [
            {
                "intent_id": "go",
                "status": "active",
                "action_supervision": "demonstrated",
                "frame_start": 0,
                "frame_stop": 10,
                "completion_frame": 10,
            }
        ],
    )
    priors = semantic_status_priors(catalog, {0: 10}, action_horizon=4)
    # Input frames 7, 8 and 9 contain respectively 1, 2 and 3 positive suffix labels.
    assert priors["task_complete"] == pytest.approx(6 / 40)


def test_composite_goal_switches_to_hold_at_its_own_terminal_boundary(tmp_path):
    catalog = _catalog(
        tmp_path,
        [
            {
                "intent_id": "go",
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_frame": 9,
            }
        ],
    )
    batch = _batch()  # starts at physical frame 7
    apply_semantic_views_to_batch(batch, catalog, step=0, seed=0, randomize=False)
    assert batch[ACTION][0, :, 15].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert torch.equal(batch[ACTION][0, :2, :3], torch.full((2, 3), 0.4))
    assert torch.equal(batch[ACTION][0, 2:, :3], torch.zeros((2, 3)))
    assert torch.equal(batch[ACTION][0, 2:, 3], torch.ones(2))


def test_phase_sampling_uses_full_episode_segments_and_hierarchical_weights(tmp_path):
    path = tmp_path / "phases.json"
    path.write_text(
        json.dumps(
            {
                "format": "lerobot.semantic_views",
                "version": 1,
                "intents": {"go": {"instructions": ["Go."]}},
                "episodes": {
                    "0": {
                        "segments": [
                            {"phase": "approach", "frame_start": 1, "frame_stop": 4},
                            {"phase": "handle_press", "frame_start": 4, "frame_stop": 6},
                        ],
                        "views": [
                            {
                                "intent_id": "go",
                                "status": "active",
                                "action_supervision": "demonstrated",
                            }
                        ],
                    },
                    "1": {
                        "segments": [
                            {
                                "phase": "handle_press",
                                "frame_start": 0,
                                "frame_stop": 3,
                                "source_group": "independent",
                            }
                        ],
                        "views": [
                            {
                                "intent_id": "go",
                                "status": "active",
                                "action_supervision": "demonstrated",
                            }
                        ],
                    },
                },
            }
        )
    )
    catalog = load_semantic_views(path)
    eligible, groups, weights, names = semantic_phase_sampling_groups(
        catalog,
        [0, 10],
        [0, 1],
        phases=["approach", "handle_press"],
        phase_weights={"approach": 1.0, "handle_press": 1.0},
        source_weights={"default": 1.0, "independent": 1.0},
    )
    assert eligible.tolist() == [1, 2, 3, 4, 5, 10, 11, 12]
    assert names == ["approach/default", "handle_press/default", "handle_press/independent"]
    assert weights == pytest.approx([0.5, 0.25, 0.25])
    assert [group.tolist() for group in groups] == [[1, 2, 3], [4, 5], [10, 11, 12]]

    eligible, groups, weights, names = semantic_phase_sampling_groups(
        catalog,
        [0, 10],
        [0, 1],
        phases=["approach", "handle_press"],
        phase_weights={"approach": 1.0, "handle_press": 1.0},
    )
    assert eligible.tolist() == [1, 2, 3, 4, 5, 10, 11, 12]
    assert names == ["approach/*", "handle_press/*"]
    assert weights == pytest.approx([0.5, 0.5])
    assert [group.tolist() for group in groups] == [[1, 2, 3], [4, 5, 10, 11, 12]]

    with pytest.raises(ValueError, match="exactly match selected source groups"):
        semantic_phase_sampling_groups(
            catalog,
            [0, 10],
            [0, 1],
            phases=["approach", "handle_press"],
            source_weights={"default": 1.0},
        )

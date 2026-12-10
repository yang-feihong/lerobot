from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.datasets.semantic_views import (
    SemanticSegment,
    SemanticView,
    SemanticViewCatalog,
    semantic_relation_sampling_groups,
)
from lerobot.policies.pi05.b2_action_transform import (
    CONTROL_EXTENDED_DATASET_ACTION_NAMES,
    DATASET_ACTION_NAMES,
)
from lerobot.scripts.lerobot_train import configure_action_bool_balance, resolve_task_complete_sampling
from lerobot.utils.constants import ACTION


class _Episodes:
    def __init__(self, length: int):
        self.rows = [{"dataset_from_index": 0, "dataset_to_index": length}]

    def __getitem__(self, item):
        if isinstance(item, str):
            return [row[item] for row in self.rows]
        return self.rows[item]


class _FakeHFDataset:
    def __init__(self, actions: np.ndarray):
        self.actions = actions

    def select_columns(self, _columns):
        return self

    def with_format(self, _format):
        return self

    def iter(self, batch_size):
        assert batch_size > 0
        yield {
            ACTION: self.actions,
            "episode_index": np.zeros(len(self.actions), dtype=np.int64),
            "frame_index": np.arange(len(self.actions), dtype=np.int64),
        }


def _fake_dataset(actions: np.ndarray, action_names=DATASET_ACTION_NAMES):
    return SimpleNamespace(
        meta=SimpleNamespace(
            fps=10,
            features={ACTION: {"names": list(action_names)}},
            episodes=_Episodes(len(actions)),
        ),
        episodes=[0],
        num_episodes=1,
        hf_dataset=_FakeHFDataset(actions),
    )


def test_completion_tail_sampling_is_monotonic_and_physically_capped():
    actions = np.zeros((8, 16), dtype=np.float32)
    actions[4:, 15] = 1
    resolved = resolve_task_complete_sampling(
        _fake_dataset(actions),
        SimpleNamespace(
            type="pi05", task_complete_sample_tail_seconds=0.2, action_predict_task_complete=True
        ),
    )
    assert resolved == ([7], {0: 7})

    actions[6, 15] = 0
    with pytest.raises(ValueError, match="monotonic"):
        resolve_task_complete_sampling(
            _fake_dataset(actions),
            SimpleNamespace(
                type="pi05", task_complete_sample_tail_seconds=0.2, action_predict_task_complete=True
            ),
        )


def test_completion_tail_sampling_excludes_episode_without_completion():
    actions = np.zeros((8, 16), dtype=np.float32)
    resolved = resolve_task_complete_sampling(
        _fake_dataset(actions),
        SimpleNamespace(
            type="pi05", task_complete_sample_tail_seconds=0.2, action_predict_task_complete=True
        ),
    )
    assert resolved == ([0], {0: 0})


def test_completion_sampling_is_disabled_when_completion_is_not_an_output():
    actions = np.zeros((8, 16), dtype=np.float32)
    assert (
        resolve_task_complete_sampling(
            _fake_dataset(actions),
            SimpleNamespace(
                type="pi05", task_complete_sample_tail_seconds=0.2, action_predict_task_complete=False
            ),
        )
        is None
    )


def test_all_boolean_priors_use_capped_starts_and_include_terminal_hold_controls():
    actions = np.zeros((5, 16), dtype=np.float32)
    actions[:, 3] = [1, 1, 0, 0, 0]
    actions[:, 4] = [0, 0, 1, 0, 0]
    actions[:, 14] = [0, -1, 0, -1, -1]
    actions[:, 15] = [0, 0, 0, 1, 1]
    policy_cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_gripper=True,
        action_predict_task_complete=True,
        gripper_target_representation="binary_position",
        action_gripper_target_true_side="negative",
        action_bool_loss_weight=4.0,
        action_bool_true_fractions={},
        chunk_size=3,
        control_frequency_hz=10,
    )
    stats = configure_action_bool_balance(
        SimpleNamespace(trainable_config=policy_cfg, resume=False), _fake_dataset(actions), {0: 4}
    )
    assert stats is not None
    assert (
        stats["arm_teleop_inactive"]["positive_labels"],
        stats["arm_teleop_inactive"]["negative_labels"],
    ) == (3, 8)
    assert (stats["arm_reset"]["positive_labels"], stats["arm_reset"]["negative_labels"]) == (3, 8)
    assert (stats["gripper_target"]["positive_labels"], stats["gripper_target"]["negative_labels"]) == (7, 4)
    assert (stats["task_complete"]["positive_labels"], stats["task_complete"]["negative_labels"]) == (5, 6)


def test_continuous_gripper_does_not_create_a_boolean_prior():
    actions = np.zeros((5, 16), dtype=np.float32)
    policy_cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=False,
        action_predict_arm_reset=False,
        action_predict_gripper=True,
        action_predict_task_complete=False,
        gripper_target_representation="continuous_position",
    )

    stats = configure_action_bool_balance(
        SimpleNamespace(trainable_config=policy_cfg, resume=False),
        _fake_dataset(actions),
    )

    assert stats is None


def test_boolean_priors_support_control_extended_dataset_actions():
    actions = np.zeros((5, len(CONTROL_EXTENDED_DATASET_ACTION_NAMES)), dtype=np.float32)
    actions[:, 3] = [1, 1, 0, 0, 0]
    actions[:, 4] = [0, 0, 1, 0, 0]
    policy_cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_gripper=True,
        action_predict_task_complete=False,
        gripper_target_representation="continuous_position",
        action_gripper_target_true_side="negative",
        action_bool_loss_weight=4.0,
        action_bool_true_fractions={},
        chunk_size=3,
        control_frequency_hz=10,
    )

    stats = configure_action_bool_balance(
        SimpleNamespace(trainable_config=policy_cfg, resume=False),
        _fake_dataset(actions, CONTROL_EXTENDED_DATASET_ACTION_NAMES),
    )

    assert stats is not None
    assert set(stats) == {"arm_teleop_inactive", "arm_reset"}
    assert policy_cfg.action_bool_true_fractions == {
        "arm_teleop_inactive": pytest.approx(0.25),
        "arm_reset": pytest.approx(0.25),
    }


def test_semantic_resume_defers_comparison_until_status_priors_are_recomputed():
    actions = np.zeros((5, len(CONTROL_EXTENDED_DATASET_ACTION_NAMES)), dtype=np.float32)
    actions[:, 3] = [1, 1, 0, 0, 0]
    actions[:, 4] = [0, 0, 1, 0, 0]
    policy_cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_gripper=True,
        action_predict_task_complete=True,
        gripper_target_representation="continuous_position",
        action_gripper_target_true_side="negative",
        action_bool_loss_weight=4.0,
        action_bool_true_fractions={
            "arm_teleop_inactive": 0.25,
            "arm_reset": 0.25,
            "task_complete": 0.2,
            "task_blocked": 0.1,
        },
        chunk_size=3,
        control_frequency_hz=10,
    )

    stats = configure_action_bool_balance(
        SimpleNamespace(
            trainable_config=policy_cfg,
            resume=True,
            resume_with_updated_dataset=False,
        ),
        _fake_dataset(actions, CONTROL_EXTENDED_DATASET_ACTION_NAMES),
        exclude_task_status=True,
    )

    assert stats is not None
    assert policy_cfg.action_bool_true_fractions == {
        "arm_teleop_inactive": pytest.approx(0.25),
        "arm_reset": pytest.approx(0.25),
    }


def test_resume_rejects_changed_boolean_priors_without_updated_dataset_opt_in():
    actions = np.zeros((5, len(CONTROL_EXTENDED_DATASET_ACTION_NAMES)), dtype=np.float32)
    actions[:, 3] = [1, 1, 0, 0, 0]
    policy_cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=False,
        action_predict_gripper=False,
        action_predict_task_complete=False,
        gripper_target_representation="continuous_position",
        action_gripper_target_true_side="negative",
        action_bool_loss_weight=4.0,
        action_bool_true_fractions={"arm_teleop_inactive": 0.5},
        chunk_size=3,
        control_frequency_hz=10,
    )

    with pytest.raises(ValueError, match="boolean priors disagree"):
        configure_action_bool_balance(
            SimpleNamespace(
                trainable_config=policy_cfg,
                resume=True,
                resume_with_updated_dataset=False,
            ),
            _fake_dataset(actions, CONTROL_EXTENDED_DATASET_ACTION_NAMES),
        )


def test_resume_recomputes_boolean_priors_for_explicitly_updated_dataset():
    actions = np.zeros((5, len(CONTROL_EXTENDED_DATASET_ACTION_NAMES)), dtype=np.float32)
    actions[:, 3] = [1, 1, 0, 0, 0]
    policy_cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=False,
        action_predict_gripper=False,
        action_predict_task_complete=False,
        gripper_target_representation="continuous_position",
        action_gripper_target_true_side="negative",
        action_bool_loss_weight=4.0,
        action_bool_true_fractions={"arm_teleop_inactive": 0.5},
        chunk_size=3,
        control_frequency_hz=10,
    )

    stats = configure_action_bool_balance(
        SimpleNamespace(
            trainable_config=policy_cfg,
            resume=True,
            resume_with_updated_dataset=True,
        ),
        _fake_dataset(actions, CONTROL_EXTENDED_DATASET_ACTION_NAMES),
    )

    assert stats["arm_teleop_inactive"]["true_fraction"] == pytest.approx(0.25)
    assert policy_cfg.action_bool_true_fractions == {"arm_teleop_inactive": pytest.approx(0.25)}


def test_stage_dataset_without_reset_positive_keeps_the_flow_channel():
    actions = np.zeros((5, len(CONTROL_EXTENDED_DATASET_ACTION_NAMES)), dtype=np.float32)
    actions[:, 3] = [1, 1, 0, 0, 0]
    policy_cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_gripper=True,
        action_predict_task_complete=False,
        gripper_target_representation="continuous_position",
        action_gripper_target_true_side="negative",
        action_bool_loss_weight=4.0,
        action_bool_true_fractions={},
        chunk_size=3,
        control_frequency_hz=10,
    )

    stats = configure_action_bool_balance(
        SimpleNamespace(trainable_config=policy_cfg, resume=False),
        _fake_dataset(actions, CONTROL_EXTENDED_DATASET_ACTION_NAMES),
    )

    assert stats["arm_reset"]["has_both_classes"] is False
    assert stats["arm_reset"]["true_fraction"] == 0.0
    assert stats["arm_reset"]["true_weight"] == 4.0
    assert stats["arm_reset"]["false_weight"] == 4.0
    assert policy_cfg.action_bool_true_fractions["arm_reset"] == 0.0


def test_semantic_phase_boolean_priors_clip_at_completion_and_add_hold_tail():
    actions = np.zeros((5, len(CONTROL_EXTENDED_DATASET_ACTION_NAMES)), dtype=np.float32)
    actions[3:, 4] = 1.0
    policy_cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_gripper=True,
        action_predict_task_complete=False,
        gripper_target_representation="continuous_position",
        action_gripper_target_true_side="negative",
        action_bool_loss_weight=4.0,
        action_bool_true_fractions={},
        chunk_size=3,
        control_frequency_hz=10,
    )
    primary = SemanticView(
        intent_id="press",
        canonical_intent="skill_press_handle",
        instructions=("Press the handle.",),
        status="active",
        action_supervision="demonstrated",
        frame_start=0,
        frame_stop=3,
        completion_frame=3,
        view_kind="primary",
    )
    catalog = SemanticViewCatalog(
        path=Path("semantic_views.json"),
        episodes={0: (primary,)},
        sha256="test",
        action_stride_dataset_frames=1,
        semantic_names=("skill_press_handle/active",),
        selected_episodes=(0,),
        segments={0: (SemanticSegment("handle_press", 0, 3, "full_episode"),)},
    )

    stats = configure_action_bool_balance(
        SimpleNamespace(trainable_config=policy_cfg, resume=False),
        _fake_dataset(actions, CONTROL_EXTENDED_DATASET_ACTION_NAMES),
        exclude_task_status=True,
        semantic_views=catalog,
        semantic_phases=["handle_press"],
        semantic_state_instruction_matrix={
            "handle_press": {
                "skill_press_handle": {
                    "status": "active",
                    "action_supervision": "demonstrated",
                    "completion_boundary": "state_end",
                }
            }
        },
    )

    assert stats["arm_teleop_inactive"]["positive_labels"] == 3
    assert stats["arm_teleop_inactive"]["negative_labels"] == 6
    assert stats["arm_reset"]["positive_labels"] == 0
    assert stats["arm_reset"]["negative_labels"] == 9


def test_semantic_phase_boolean_priors_include_internal_completion_tail():
    actions = np.zeros((5, len(CONTROL_EXTENDED_DATASET_ACTION_NAMES)), dtype=np.float32)
    policy_cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_gripper=False,
        action_predict_task_complete=True,
        gripper_target_representation="continuous_position",
        action_gripper_target_true_side="negative",
        action_bool_loss_weight=4.0,
        action_bool_true_fractions={},
        chunk_size=3,
        control_frequency_hz=10,
    )
    primary = SemanticView(
        intent_id="open",
        canonical_intent="goal_open",
        instructions=("Open the door.",),
        status="active",
        action_supervision="demonstrated",
        frame_start=0,
        frame_stop=4,
        completion_frame=2,
        view_kind="primary",
    )
    catalog = SemanticViewCatalog(
        path=Path("semantic_views.json"),
        episodes={0: (primary,)},
        sha256="test",
        action_stride_dataset_frames=1,
        semantic_names=("goal_open/active",),
        selected_episodes=(0,),
        segments={0: (SemanticSegment("handle_press", 0, 4, "full_episode"),)},
    )

    stats = configure_action_bool_balance(
        SimpleNamespace(trainable_config=policy_cfg, resume=False),
        _fake_dataset(actions, CONTROL_EXTENDED_DATASET_ACTION_NAMES),
        semantic_views=catalog,
        semantic_phases=["handle_press"],
        semantic_state_instruction_matrix={
            "handle_press": {
                "goal_open": {
                    "status": "active",
                    "action_supervision": "demonstrated",
                    "completion_boundary": "goal_end",
                }
            }
        },
    )

    assert stats["task_complete"]["positive_labels"] == 9
    assert stats["task_complete"]["negative_labels"] == 3
    assert stats["arm_teleop_inactive"]["positive_labels"] == 9
    assert stats["arm_teleop_inactive"]["negative_labels"] == 3
    assert stats["arm_reset"]["positive_labels"] == 0
    assert stats["arm_reset"]["negative_labels"] == 12


@pytest.mark.parametrize("filter_static", [False, True])
def test_semantic_phase_boolean_priors_average_multiple_goal_views(filter_static):
    actions = np.zeros((5, len(CONTROL_EXTENDED_DATASET_ACTION_NAMES)), dtype=np.float32)
    policy_cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_gripper=False,
        action_predict_task_complete=True,
        gripper_target_representation="continuous_position",
        action_gripper_target_true_side="negative",
        action_bool_loss_weight=4.0,
        action_bool_true_fractions={},
        chunk_size=2,
        control_frequency_hz=10,
    )
    finish_current_goal = SemanticView(
        intent_id="approach",
        canonical_intent="goal_approach",
        instructions=("Approach the door.",),
        status="active",
        action_supervision="demonstrated",
        frame_start=0,
        frame_stop=3,
        completion_frame=3,
        view_kind="goal_conditioned",
    )
    continue_to_future_goal = SemanticView(
        intent_id="open",
        canonical_intent="goal_open",
        instructions=("Open the door.",),
        status="active",
        action_supervision="demonstrated",
        frame_start=0,
        frame_stop=5,
        completion_frame=4,
        view_kind="goal_conditioned",
    )
    catalog = SemanticViewCatalog(
        path=Path("semantic_views.json"),
        episodes={0: (finish_current_goal, continue_to_future_goal)},
        sha256="test",
        action_stride_dataset_frames=1,
        semantic_names=("goal_approach/active", "goal_open/active"),
        selected_episodes=(0,),
        segments={0: (SemanticSegment("approach", 0, 3, "full_episode"),)},
    )

    if filter_static:
        catalog = replace(catalog, static_first_action_frames=frozenset({(0, 0), (0, 1)}))
    stats = configure_action_bool_balance(
        SimpleNamespace(trainable_config=policy_cfg, resume=False),
        _fake_dataset(actions, CONTROL_EXTENDED_DATASET_ACTION_NAMES),
        semantic_views=catalog,
        semantic_phases=["approach"],
        semantic_state_instruction_matrix={
            "approach": {
                "goal_approach": {
                    "status": "active",
                    "action_supervision": "demonstrated",
                    "completion_boundary": "state_end",
                },
                "goal_open": {
                    "status": "active",
                    "action_supervision": "demonstrated",
                    "completion_boundary": "future_goal_end",
                },
            }
        },
    )

    # Six action labels are sampled.  Only the final label of the approach-goal
    # view is complete; that view is selected with probability 1/2.
    assert stats["task_complete"]["positive_labels"] == pytest.approx(0.5)
    assert stats["task_complete"]["negative_labels"] == pytest.approx(1.5 if filter_static else 5.5)
    assert stats["arm_teleop_inactive"]["positive_labels"] == pytest.approx(0.5)
    assert stats["arm_teleop_inactive"]["negative_labels"] == pytest.approx(1.5 if filter_static else 5.5)
    assert stats["arm_reset"]["positive_labels"] == 0
    assert stats["arm_reset"]["negative_labels"] == (2 if filter_static else 6)


def test_cell_balanced_boolean_priors_follow_pair_counts_not_available_view_counts():
    actions = np.zeros((5, 25), dtype=np.float32)
    dataset = _fake_dataset(actions, CONTROL_EXTENDED_DATASET_ACTION_NAMES)
    cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_gripper=False,
        action_predict_task_complete=True,
        gripper_target_representation="continuous_position",
        action_gripper_target_true_side="negative",
        action_bool_loss_weight=4.0,
        action_bool_true_fractions={},
        chunk_size=1,
        control_frequency_hz=10,
    )
    catalog = SemanticViewCatalog(
        Path("unused"),
        {
            0: (
                SemanticView(
                    "approach",
                    "goal_approach",
                    ("Approach.",),
                    "active",
                    "demonstrated",
                    frame_start=0,
                    frame_stop=3,
                    completion_frame=2,
                ),
                SemanticView(
                    "open",
                    "goal_open",
                    ("Open.",),
                    "active",
                    "demonstrated",
                    frame_start=0,
                    frame_stop=5,
                    completion_frame=7,
                ),
            )
        },
        "sha",
        1,
        (),
        (0,),
        {0: (SemanticSegment("approach", 0, 5),)},
        episode_domains={0: "real"},
    )
    matrix = {
        "approach": {
            "goal_approach": {
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_boundary": "goal_end",
            },
            "goal_open": {
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_boundary": "future_goal_end",
            },
        }
    }
    plan = semantic_relation_sampling_groups(catalog, [0], [0], state_instruction_matrix=matrix)
    stats = configure_action_bool_balance(
        SimpleNamespace(trainable_config=cfg, resume=False),
        dataset,
        semantic_views=catalog,
        semantic_phases=["approach"],
        semantic_state_instruction_matrix=matrix,
        relation_sampling=plan,
    )
    assert stats["task_complete"]["true_fraction"] == pytest.approx(1 / 6)
    assert stats["arm_teleop_inactive"]["true_fraction"] == pytest.approx(1 / 6)


def test_arm_mode_overlap_is_rejected_during_dataset_preflight():
    actions = np.zeros((5, len(CONTROL_EXTENDED_DATASET_ACTION_NAMES)), dtype=np.float32)
    actions[2, 3:5] = 1.0
    policy_cfg = SimpleNamespace(
        type="pi05",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_gripper=False,
        action_predict_task_complete=False,
        gripper_target_representation="continuous_position",
        action_gripper_target_true_side="negative",
        action_bool_loss_weight=4.0,
        action_bool_true_fractions={},
        chunk_size=3,
        control_frequency_hz=10,
    )

    with pytest.raises(ValueError, match="episode=0, frame=2"):
        configure_action_bool_balance(
            SimpleNamespace(trainable_config=policy_cfg, resume=False),
            _fake_dataset(actions, CONTROL_EXTENDED_DATASET_ACTION_NAMES),
        )

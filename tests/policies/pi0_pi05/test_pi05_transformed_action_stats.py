from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from datasets import Dataset

from lerobot.datasets.semantic_views import (
    SemanticSegment,
    SemanticView,
    SemanticViewCatalog,
    with_incomplete_static_start_filter,
)
from lerobot.policies.pi05.b2_action_transform import (
    CONTROL_EXTENDED_DATASET_ACTION_NAMES,
    DATASET_ACTION_NAMES,
    HEIGHT_INVARIANT_EE_STATE_NAMES,
    action_schema_kwargs,
    b2_execution_action_names,
    b2_pose_delta_action_names,
    make_pi05_action_stats,
)
from lerobot.policies.pi05.transformed_action_stats import (
    assert_transformed_action_stats_equal,
    compute_transformed_action_stats,
    is_task_complete_schema_extension,
    is_task_status_schema_extension,
    load_transformed_action_stats,
    save_transformed_action_stats,
    transformed_action_schemas_equal,
    transformed_action_stats_ee_valid_count,
    validate_transformed_action_stats,
)
from lerobot.utils.constants import ACTION, OBS_STATE


def test_updated_source_statistics_require_explicit_opt_in_and_same_schema():
    from copy import deepcopy
    saved = {'schema': {'ee_supervision_source': 'control_action', 'action_names': ['ee_x']}}
    measured = deepcopy(saved)
    measured['schema']['ee_supervision_source'] = 'recorded_action'
    assert not transformed_action_schemas_equal(saved, measured)
    assert transformed_action_schemas_equal(saved, measured, allow_ee_source_update=True)
    measured['schema']['action_names'].append('extra')
    assert not transformed_action_schemas_equal(saved, measured, allow_ee_source_update=True)


@pytest.mark.parametrize("source,delta", [("control_action", 0.02), ("recorded_action", 0.01)])
def test_transformed_stats_follow_episode_deltas_and_active_endpoint_mask(tmp_path, source, delta, monkeypatch) -> None:
    from lerobot.policies.pi05 import transformed_action_stats as stats_module
    reducer = stats_module._reduce_action_values

    def contiguous_columns(parts, total):
        assert all(block.flags.c_contiguous for column in parts for block in column)
        return reducer(parts, total)

    monkeypatch.setattr(stats_module, "_reduce_action_values", contiguous_columns)
    actions = np.zeros((6, 16), dtype=np.float32)
    actions[:, 5] = 1.0
    actions[:, 9] = 1.0
    actions[:3, 11] = [0.0, 0.01, 0.02]
    actions[3:, 11] = [10.0, 10.01, 10.02]
    actions[2, 3] = 1.0
    actions[:, 14] = [-1.0471976, 0.0, -1.0471976, 0.0, -1.0471976, 0.0]
    stored_actions = np.zeros((6, 25), dtype=np.float32)
    stored_actions[:, :16] = actions
    stored_actions[:, 16:25] = actions[:, 5:14]
    stored_actions[:, 22] *= 2
    hf_dataset = Dataset.from_dict(
        {
            ACTION: stored_actions.tolist(),
            "episode_index": [0, 0, 0, 1, 1, 1],
            "frame_index": [0, 1, 2, 0, 1, 2],
        }
    )
    meta = SimpleNamespace(
        fps=50.0,
        features={ACTION: {"names": list(CONTROL_EXTENDED_DATASET_ACTION_NAMES)}},
    )
    dataset = SimpleNamespace(
        hf_dataset=hf_dataset,
        meta=meta,
        root=tmp_path,
        repo_id="local/synthetic",
        num_frames=6,
        num_episodes=2,
    )
    config = SimpleNamespace(
        model_ee_frame=None,
        io_schema_resolved=True,
        action_dt_seconds=0.02,
        control_frequency_hz=50.0,
        b2_action_representation="velocity",
        z1_action_representation="ee_delta",
        ee_delta_rotation_representation="rotvec",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_ee_pose=True,
        action_predict_gripper=True,
        action_predict_task_complete=True,
        action_predict_task_blocked=False,
        dataset_action_feature_names=list(CONTROL_EXTENDED_DATASET_ACTION_NAMES),
        b2_global_pose_state_indices=None,
        ee_supervision_source=source,
        ee_target_dataset_semantics="joint_control_inactive_interpolated",
        ee_delta_supervision_mode="active_only",
        gripper_target_representation="binary_position",
    )
    config.action_feature_names = b2_execution_action_names(
        list(DATASET_ACTION_NAMES), **action_schema_kwargs(config)
    )

    payload = compute_transformed_action_stats(dataset, config)

    assert payload["counts"]["all_transitions"] == 4
    assert payload["counts"]["ee_active_non_reset_both_endpoints"] == 3
    assert transformed_action_stats_ee_valid_count(payload) == 3
    names = payload["schema"]["action_names"]
    x_index = names.index("height_invariant_ee_delta_x")
    assert payload["stats"][ACTION]["q01"][x_index] == pytest.approx(delta, abs=1e-6)
    assert payload["stats"][ACTION]["q99"][x_index] == pytest.approx(delta, abs=1e-6)

    path = save_transformed_action_stats(payload, tmp_path / "stats.json")
    loaded = load_transformed_action_stats(path)
    validate_transformed_action_stats(loaded, dataset, config)
    config.ee_supervision_source = "recorded_action" if source == "control_action" else "control_action"
    with pytest.raises(ValueError, match="ee_supervision_source"):
        validate_transformed_action_stats(loaded, dataset, config)
    config.ee_supervision_source = source
    assert_transformed_action_stats_equal(loaded, payload)

    raw_stats = {
        ACTION: {
            key: np.zeros(16, dtype=np.float32)
            for key in ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99")
        }
    }
    raw_stats[ACTION]["count"] = np.asarray([6])
    normalized_stats = make_pi05_action_stats(
        raw_stats,
        transformed_action_stats=loaded["stats"][ACTION],
        dt=0.02,
        chunk_size=50,
        **action_schema_kwargs(config),
    )
    assert len(normalized_stats[ACTION]["q01"]) == 13
    assert normalized_stats[ACTION]["q01"][x_index] == pytest.approx(delta, abs=1e-6)


def test_transformed_stats_valid_count_supports_all_transition_schema() -> None:
    assert transformed_action_stats_ee_valid_count({"counts": {"ee_all_transitions": 17}}) == 17


def test_transformed_stats_only_traverse_selected_semantic_phase(tmp_path) -> None:
    actions = np.zeros((8, 25), dtype=np.float32)
    actions[:, 3] = 1.0
    actions[:, 5] = 0.1
    actions[:, 9] = 1.0
    actions[:, 14] = np.tile([-1.0471976, 0.0], 4)
    actions[:, 16:25] = actions[:, 5:14]
    dataset = SimpleNamespace(
        hf_dataset=Dataset.from_dict(
            {
                ACTION: actions.tolist(),
                "episode_index": [0] * 8,
                "frame_index": list(range(8)),
            }
        ),
        meta=SimpleNamespace(
            fps=50.0,
            features={ACTION: {"names": list(CONTROL_EXTENDED_DATASET_ACTION_NAMES)}},
        ),
        root=tmp_path,
        repo_id="local/semantic",
        num_frames=8,
        num_episodes=1,
    )
    config = SimpleNamespace(
        model_ee_frame=None,
        io_schema_resolved=True,
        action_dt_seconds=0.02,
        control_frequency_hz=50.0,
        b2_action_representation="velocity",
        z1_action_representation="ee_delta",
        ee_delta_rotation_representation="rotvec",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_ee_pose=True,
        action_predict_gripper=True,
        action_predict_task_complete=False,
        action_predict_task_blocked=False,
        dataset_action_feature_names=list(CONTROL_EXTENDED_DATASET_ACTION_NAMES),
        ee_supervision_source="control_action",
        ee_target_dataset_semantics="joint_control_inactive_interpolated",
        ee_delta_supervision_mode="all",
        gripper_target_representation="binary_position",
    )
    config.action_feature_names = b2_execution_action_names(
        list(DATASET_ACTION_NAMES), **action_schema_kwargs(config)
    )
    primary = SemanticView(
        intent_id="open",
        canonical_intent="open",
        instructions=("Open the door.",),
        status="active",
        action_supervision="demonstrated",
        frame_start=2,
        frame_stop=6,
        view_kind="primary",
    )
    catalog = SemanticViewCatalog(
        Path("semantic_views.json"),
        {0: (primary,)},
        "test-sha",
        1,
        ("open/active",),
        (0,),
        {0: (SemanticSegment("handle_press", 2, 6, "full_episode"),)},
    )

    payload = compute_transformed_action_stats(
        dataset,
        config,
        semantic_views=catalog,
        semantic_phases=["handle_press"],
        semantic_state_instruction_matrix={
            "handle_press": {
                "open": {
                    "status": "active",
                    "action_supervision": "demonstrated",
                    "completion_boundary": "none",
                }
            }
        },
    )

    assert payload["counts"]["all_transitions"] == 4
    assert payload["dataset"]["semantic_view_sha256"] == "test-sha"
    assert payload["dataset"]["semantic_phases"] == ["handle_press"]
    assert payload["dataset"]["semantic_state_instruction_matrix"] == {
        "handle_press": {
            "open": {
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_boundary": "none",
            }
        }
    }


def test_task_complete_schema_extension_only_allows_appended_completion() -> None:
    base_schema = {
        "include_task_complete": False,
        "action_names": ["b2_vx", "gripper_target"],
        "control_frequency_hz": 50.0,
    }
    extended_schema = {
        **base_schema,
        "include_task_complete": True,
        "action_names": ["b2_vx", "gripper_target", "task_complete"],
    }

    assert is_task_complete_schema_extension({"schema": base_schema}, {"schema": extended_schema})
    assert not is_task_complete_schema_extension(
        {"schema": base_schema},
        {"schema": {**extended_schema, "control_frequency_hz": 25.0}},
    )
    assert not is_task_complete_schema_extension(
        {"schema": base_schema},
        {"schema": {**extended_schema, "action_names": ["task_complete", "b2_vx", "gripper_target"]}},
    )


def test_task_status_schema_extension_supports_complete_and_blocked_channels() -> None:
    base = {
        "include_task_complete": False,
        "include_task_blocked": False,
        "action_names": ["b2_vx", "gripper_target"],
        "control_frequency_hz": 50.0,
    }
    both = {
        **base,
        "include_task_complete": True,
        "include_task_blocked": True,
        "action_names": ["b2_vx", "gripper_target", "task_complete", "task_blocked"],
    }
    complete_only = {
        **base,
        "include_task_complete": True,
        "action_names": ["b2_vx", "gripper_target", "task_complete"],
    }
    add_blocked = {
        **complete_only,
        "include_task_blocked": True,
        "action_names": ["b2_vx", "gripper_target", "task_complete", "task_blocked"],
    }

    assert is_task_status_schema_extension({"schema": base}, {"schema": both})
    assert is_task_status_schema_extension({"schema": complete_only}, {"schema": add_blocked})
    assert not is_task_status_schema_extension({"schema": both}, {"schema": complete_only})


def test_missing_blocked_schema_flag_is_backward_compatible_with_false() -> None:
    old = {"schema": {"include_task_complete": True, "action_names": ["task_complete"]}}
    current = {
        "schema": {
            "include_task_complete": True,
            "include_task_blocked": False,
            "action_names": ["task_complete"],
        }
    }
    assert transformed_action_schemas_equal(old, current)


@pytest.mark.parametrize("b2_representation", ["velocity", "pose_delta"])
@pytest.mark.parametrize("z1_representation", ["ee_delta", "ee_state_delta"])
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("model_frame", [None, "legacy", "physical"])
@pytest.mark.parametrize("intervention", [False, True])
def test_transformed_stats_support_all_formal_representation_pairs(
    tmp_path, b2_representation: str, z1_representation: str, filtered: bool, model_frame, intervention
) -> None:
    frames = 8
    canonical = np.zeros((frames, 16), dtype=np.float32)
    canonical[:, :3] = np.asarray([0.3, -0.1, 0.2], dtype=np.float32)
    canonical[:, 5] = 1.0
    canonical[:, 9] = 1.0
    canonical[:, 11] = np.arange(frames, dtype=np.float32) * 0.01
    canonical[:, 14] = np.where(np.arange(frames) % 2, 0.0, -1.0471976)
    stored = np.zeros((frames, 25), dtype=np.float32)
    stored[:, :16] = canonical
    stored[:, 16:25] = canonical[:, 5:14]
    if filtered:
        stored[[0, 3], :3] = 0
        stored[[0, 3], 3] = 1
    state = np.zeros((frames, 9), dtype=np.float32)
    state[:, 0] = 1.0
    state[:, 4] = 1.0
    dataset = SimpleNamespace(
        hf_dataset=Dataset.from_dict(
            {
                ACTION: stored.tolist(),
                OBS_STATE: state.tolist(),
                "episode_index": [0] * frames,
                "frame_index": list(range(frames)),
            }
        ),
        meta=SimpleNamespace(
            fps=50.0,
            features={
                ACTION: {"names": list(CONTROL_EXTENDED_DATASET_ACTION_NAMES)},
                OBS_STATE: {"names": list(HEIGHT_INVARIANT_EE_STATE_NAMES)},
            },
        ),
        root=tmp_path,
        repo_id="local/all-modes",
        num_frames=frames,
        num_episodes=1,
    )
    config = SimpleNamespace(
        io_schema_resolved=True,
        action_dt_seconds=0.02,
        control_frequency_hz=50.0,
        chunk_size=4,
        b2_action_representation=b2_representation,
        model_ee_frame=None,
        z1_action_representation=z1_representation,
        ee_delta_rotation_representation="rotvec",
        action_predict_arm_teleop_inactive=True,
        action_predict_arm_reset=True,
        action_predict_ee_pose=True,
        action_predict_gripper=True,
        action_predict_task_complete=True,
        action_predict_task_blocked=False,
        dataset_action_feature_names=list(CONTROL_EXTENDED_DATASET_ACTION_NAMES),
        ee_supervision_source="control_action",
        ee_state_anchor_indices=list(range(9)),
        ee_target_dataset_semantics="joint_control_inactive_interpolated",
        ee_delta_supervision_mode="all",
        gripper_target_representation="binary_position",
    )
    name_fn = b2_execution_action_names
    if b2_representation == "pose_delta":
        name_fn = b2_pose_delta_action_names
    config.action_feature_names = name_fn(
        list(CONTROL_EXTENDED_DATASET_ACTION_NAMES), **action_schema_kwargs(config)
    )

    kwargs = {}
    if filtered:
        catalog = SemanticViewCatalog(
            Path("unused"),
            {
                0: (
                    SemanticView(
                        "open",
                        "goal_open",
                        ("Open.",),
                        "active",
                        "demonstrated",
                        frame_start=0,
                        frame_stop=frames,
                        completion_frame=3,
                    ),
                )
            },
            "sha",
            1,
            (),
            (0,),
            {0: (SemanticSegment("handle_press", 0, frames),)},
        )
        kwargs = {
            "semantic_views": with_incomplete_static_start_filter(catalog, dataset),
            "semantic_phases": ["handle_press"],
            "semantic_state_instruction_matrix": {
                "handle_press": {
                    "goal_open": {
                        "status": "active",
                        "action_supervision": "demonstrated",
                        "completion_boundary": "goal_end",
                    }
                }
            },
        }
    if intervention:
        import json
        from dataclasses import replace
        from lerobot.action_supervision import CONTRACT, SIDECAR, load_action_supervision
        (tmp_path/'meta').mkdir(exist_ok=True)
        (tmp_path/'meta/info.json').write_text(json.dumps(dict(total_episodes=1,action_supervision=CONTRACT)))
        (tmp_path/SIDECAR).write_text(json.dumps(dict(contract=CONTRACT,episodes={'0':dict(
            recording_id='synthetic',frames=frames,expert_ranges=[[0,3],[5,8]])})))
        if filtered:
            kwargs['semantic_views']=replace(kwargs['semantic_views'],action_supervision=load_action_supervision(tmp_path))
    baseline = compute_transformed_action_stats(dataset, config, **kwargs)
    if intervention:
        # Change only model commands; no transformed action statistic may move.
        changed = stored.copy();changed[3:5, :3] = 999
        dataset.hf_dataset = Dataset.from_dict({ACTION:changed.tolist(),OBS_STATE:state.tolist(),
            'episode_index':[0]*frames,'frame_index':list(range(frames))})
    if model_frame is not None:
        import json
        from lerobot.datasets.ee_frame_adapter import EpisodeEEFrameAdapter
        from lerobot.utils.ee_frames import EE_FRAME_CONTRACT
        (tmp_path / "meta").mkdir(exist_ok=True)
        (tmp_path / "diagnostics").mkdir()
        (tmp_path / "meta/ee_frames.json").write_text(json.dumps({
            "version": 1, "ee_frame_contract": EE_FRAME_CONTRACT, "recordings": {"synthetic": "legacy"}}))
        (tmp_path / "diagnostics/conversion_manifest.json").write_text(json.dumps({
            "bags": {"synthetic": {"status": "done", "episode_index": 0}}}))
        config.model_ee_frame = model_frame
        dataset.reader = SimpleNamespace(ee_frame_adapter=EpisodeEEFrameAdapter(
            tmp_path, dataset.meta.features, model_frame, {0}))
    payload = compute_transformed_action_stats(dataset, config, **kwargs)
    for metric in baseline["stats"][ACTION]:
        np.testing.assert_allclose(payload["stats"][ACTION][metric], baseline["stats"][ACTION][metric], atol=1e-6)
    if filtered and not intervention:
        expected = 6
        if b2_representation == "pose_delta" or z1_representation == "ee_state_delta":
            expected = (
                frames - (config.chunk_size + int(z1_representation == "ee_delta") - 1) - 1
            ) * config.chunk_size
        assert payload["counts"]["all_transitions"] == expected

    assert payload["schema"]["representation"] == b2_representation
    assert payload["schema"]["z1_representation"] == z1_representation
    assert len(payload["stats"][ACTION]["q01"]) == 13

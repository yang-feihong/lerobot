"""Stage-entry lookback changes sampling ranges, never physical supervision."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Dataset

from lerobot.common.semantic_input_audit import SemanticInputAudit
from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.datasets.semantic_views import (
    SemanticSegment,
    SemanticView,
    SemanticViewCatalog,
    apply_semantic_views_to_batch,
    semantic_relation_sampling_groups,
    semantic_sample_views,
    semantic_state_for_frame,
    semantic_status_priors,
    stage_entry_start,
    with_semantic_temporal_filter,
    with_stage_entry_lookback,
)
from lerobot.policies.pi05.transformed_action_stats import _semantic_start_frames
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE


@pytest.mark.parametrize("poses,expected", [
    ([[0.6, 0, 0], [0.5, 0, 0], [0.2, 0, 0], [0, 0, 0]], 1),
    # The first crossing encountered walking backwards, not the earliest crossing.
    ([[0.6, 0, 0], [0.1, 0, 0], [0.5, 0, 0], [0, 0, 0]], 2),
    ([[0, 0, 1], [0, 0, np.pi / 6], [0, 0, 0]], 1),
    ([[0, 0.5, 0], [0, 0, 0]], 0),
    ([[0, 0, np.deg2rad(-150)], [0, 0, np.deg2rad(-179)], [0, 0, np.deg2rad(179)]], 0),
    ([[0.2, 0, 0], [0.1, 0, 0], [0, 0, 0]], 0),
])
def test_backward_threshold(poses, expected):
    assert stage_entry_start(np.array(poses), len(poses) - 1, 0) == expected


def test_lookback_respects_predecessor_start_and_rejects_invalid_poses():
    poses = np.array([[1, 0, 0], [0.1, 0, 0], [0, 0, 0]])
    assert stage_entry_start(poses, 2, 1) == 1
    with pytest.raises(ValueError, match="finite"):
        stage_entry_start(np.array([[np.nan, 0, 0]]), 0, 0)
    with pytest.raises(ValueError, match="bounds"):
        stage_entry_start(poses, 3, 0)


def fixture(predecessor="approach", phase="handle_press", namespace="", *, offset=0, mapped=False):
    prefix = f"{namespace}::" if namespace else ""
    predecessor, phase, intent = prefix + predecessor, prefix + phase, prefix + "goal"
    segments = (SemanticSegment(predecessor, 0, 4, "approach_source"),
                SemanticSegment(phase, 4, 8, "stage2_source"))
    view = SemanticView("goal", intent, ("Perform the manipulation.",), "active", "demonstrated",
                        frame_start=0, frame_stop=8, completion_frame=6)
    catalog = SemanticViewCatalog(Path("unused"), {0: (view,)}, "sha", 1, (), (0,),
                                 {0: segments}, episode_domains={0: "simulation"},
                                 physical_segments={0: tuple(replace(s, source_group="physical") for s in segments)})
    # Threshold-crossing frame 1. Column order deliberately differs from x/y/yaw.
    values = [[0, x, 0, 99] for x in [0.8, 0.5, 0.2, 0.1, 0, 0, 0, 0]]
    table_values = values if mapped else [[0, 0, 0, 0]] * offset + values
    dataset = SimpleNamespace(
        episodes=[0], hf_dataset=Dataset.from_dict({OBS_STATE: table_values}),
        meta=SimpleNamespace(total_episodes=1, features={OBS_STATE: {
            "names": ["b2_yaw", "b2_position_x", "b2_position_y", "unused"]}},
            episodes={0: {"dataset_from_index": offset, "dataset_to_index": offset + 8}}),
        reader=SimpleNamespace(_absolute_to_relative_idx=(
            {offset + i: i for i in range(8)} if mapped else None)),
    )
    relation = {"status": "active", "action_supervision": "demonstrated", "completion_boundary": "goal_end"}
    return catalog, dataset, {phase: {intent: relation}}, phase, intent


@pytest.mark.parametrize("predecessor,phase,namespace", [
    ("approach", "handle_press", "push_door"),
    ("approach", "handle_press", "pull_door"),
    ("object_approach", "external_object_grasp", "external_grasp"),
    ("approach", "handle_press", ""),
])
@pytest.mark.parametrize("mapped", [False, True])
def test_shared_index_for_all_three_tasks(predecessor, phase, namespace, mapped):
    catalog, dataset, matrix, phase, intent = fixture(predecessor, phase, namespace, offset=12, mapped=mapped)
    indexed = with_stage_entry_lookback(catalog, dataset)
    assert indexed.stage_entry_starts == {(0, phase): 1}
    assert catalog.stage_entry_starts == {}  # Validation/original catalog unaffected.
    assert indexed.segments is catalog.segments
    assert indexed.physical_segments is catalog.physical_segments
    assert indexed.episodes is catalog.episodes
    plan = semantic_relation_sampling_groups(indexed, [0], [0], state_instruction_matrix=matrix)
    assert plan.frame_groups[0].tolist() == list(range(1, 8))
    assert plan.group_weights == [1]
    assert plan.names[0].endswith("/simulation/*")
    assert semantic_sample_views(indexed, 0, 1, matrix)[0].canonical_intent == intent
    assert not semantic_sample_views(indexed, 0, 0, matrix)
    assert semantic_state_for_frame(indexed, 0, 1, matrix, intent=intent).phase == phase
    assert _semantic_start_frames(indexed, 0, 8, [phase], matrix).tolist() == list(range(1, 8))
    priors = semantic_status_priors(indexed, {0: 8}, action_horizon=1, relation_sampling=plan)
    assert priors["task_complete"] == pytest.approx(2 / 7)
    batch = {"episode_index": torch.tensor([0]), "frame_index": torch.tensor([1]),
             "semantic_sampling_intent": [intent], "task": ["old"], ACTION: torch.ones(1, 7, 25)}
    apply_semantic_views_to_batch(batch, indexed, seed=0, step=0, randomize=False,
                                  state_instruction_matrix=matrix)
    assert batch["task"] == ["Perform the manipulation."]
    # Completion stays at frame 6, not the physical boundary at frame 4.
    assert batch[ACTION][0, :, 15].tolist() == [0, 0, 0, 0, 0, 1, 1]


def test_no_extension_for_standalone_gap_wrong_predecessor_or_unselected_stage():
    catalog, dataset, _, phase, _ = fixture()
    first, second = catalog.physical_segments[0]
    assert with_stage_entry_lookback(catalog, dataset, phases=["approach"]).stage_entry_starts == {}
    for physical, selected in [
        ((second,), catalog.segments[0]),
        ((replace(first, frame_stop=3), second), catalog.segments[0]),
        ((replace(first, phase="other"), second), catalog.segments[0]),
        ((first, second), catalog.segments[0][:1]),
    ]:
        assert with_stage_entry_lookback(replace(catalog, physical_segments={0: physical},
                                               segments={0: selected}), dataset).stage_entry_starts == {}


def test_image_prefix_clips_lookback_and_source_weights_still_apply():
    catalog, dataset, matrix, phase, _ = fixture()
    catalog = replace(catalog, image_valid_start_frames={0: 2})
    indexed = with_stage_entry_lookback(catalog, dataset)
    assert indexed.stage_entry_starts == {(0, phase): 2}
    plan = semantic_relation_sampling_groups(indexed, [0], [0], state_instruction_matrix=matrix,
                                             source_weights={"stage2_source": 1})
    assert plan.frame_groups[0].tolist() == list(range(2, 8))
    assert plan.names[0].endswith("/stage2_source")


def test_overlapping_entry_and_approach_stats_are_unique():
    catalog, dataset, matrix, phase, intent = fixture()
    matrix["approach"] = {intent: {**matrix[phase][intent], "completion_boundary": "future_goal_end"}}
    indexed = with_stage_entry_lookback(catalog, dataset)
    assert _semantic_start_frames(indexed, 0, 8, ["approach", phase], matrix).tolist() == list(range(8))
    assert semantic_state_for_frame(indexed, 0, 1, matrix, intent=intent).phase == "approach"


def test_borrowed_frame_reader_keeps_image_state_history_and_targets_on_actual_clock():
    catalog, dataset, matrix, _, intent = fixture()
    indexed = with_stage_entry_lookback(catalog, dataset)
    reader = DatasetReader.__new__(DatasetReader)
    reader.action_supervision = {}
    reader._random_history_sampling = reader._state_history_sampling = None
    reader._valid_frame_ranges = reader._semantic_catalog = None
    reader.delta_indices = {"base": [-1, 0], "wrist": [-1, 0], OBS_STATE: [-1, 0], ACTION: [0, 1, 2, 3]}
    reader._meta = dataset.meta
    dataset.reader = reader
    filtered = with_semantic_temporal_filter(indexed, dataset)
    assert semantic_sample_views(filtered, 0, 1, matrix)
    indices, _ = reader._get_query_indices(1, 0, semantic_intent=intent)
    assert indices == {"base": [0, 1], "wrist": [0, 1], OBS_STATE: [0, 1], ACTION: [1, 2, 3, 4]}


def test_actual_input_audit_accepts_borrowed_stage2_instruction(tmp_path):
    catalog, dataset, matrix, phase, intent = fixture()
    indexed = with_stage_entry_lookback(catalog, dataset)
    audit = SemanticInputAudit(indexed, matrix, SimpleNamespace(decode=lambda *args, **kwargs: "decoded"),
                               tmp_path / "audit.json")
    language = "Perform the manipulation."
    batch = {"episode_index": torch.tensor([0]), "frame_index": torch.tensor([1]),
             "semantic_view_name": [f"{intent}/active"], "task": [f"Task: {language};\nAction: "],
             OBS_LANGUAGE_TOKENS: torch.tensor([[1, 2]]),
             OBS_LANGUAGE_ATTENTION_MASK: torch.tensor([[True, True]])}
    audit.record(batch, [language], 0)
    assert f"{phase}/{intent}" in audit.examples


def test_task_cell_masses_do_not_depend_on_lookback_pool_size():
    catalogs, matrices, states = [], {}, []
    for episode, (predecessor, phase, namespace) in enumerate([
        ("approach", "handle_press", "push_door"),
        ("approach", "handle_press", "pull_door"),
        ("object_approach", "external_object_grasp", "external_grasp"),
    ]):
        catalog, dataset, matrix, phase, _ = fixture(predecessor, phase, namespace)
        catalog = with_stage_entry_lookback(catalog, dataset)
        catalogs.append((episode, catalog))
        matrices.update(matrix)
        states.append(phase)
    merged = replace(catalogs[0][1],
                     episodes={ep: c.episodes[0] for ep, c in catalogs},
                     segments={ep: c.segments[0] for ep, c in catalogs},
                     episode_domains=dict.fromkeys(range(3), "simulation"),
                     stage_entry_starts={(ep, states[ep]): ep + 1 for ep in range(3)})
    plan = semantic_relation_sampling_groups(merged, [0, 8, 16], [0, 1, 2], state_instruction_matrix=matrices)
    assert plan.group_weights == pytest.approx([1 / 3] * 3)
    assert sorted(map(len, plan.frame_groups)) == [5, 6, 7]


def test_old_statistics_cannot_silently_bypass_changed_entry_sampling(tmp_path, monkeypatch):
    from lerobot.policies.pi05 import transformed_action_stats as stats_module

    catalog, dataset, _, _, _ = fixture()
    indexed = with_stage_entry_lookback(catalog, dataset)
    dataset.root = tmp_path / "release_history" / "recipe" / ("a" * 64)
    dataset.repo_id = "local/test"
    saved = {"dataset": {"root": str(dataset.root), "repo_id": dataset.repo_id}}
    monkeypatch.setattr(stats_module, "load_transformed_action_stats", lambda path: saved)
    with pytest.raises(ValueError, match="stage_entry_starts.*explicit dataset fork"):
        stats_module._restore_immutable_statistics(
            "unused", dataset, None, None, configuration_path=None, semantic_views=indexed,
            semantic_phases=[], semantic_view_kind_weights={}, semantic_state_instruction_matrix={})

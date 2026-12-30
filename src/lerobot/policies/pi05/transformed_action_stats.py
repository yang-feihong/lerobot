#!/usr/bin/env python

from __future__ import annotations

import json
import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.datasets.semantic_views import (
    SemanticViewCatalog,
    _view_kind_weight,
    apply_semantic_views_to_batch,
    semantic_sample_views,
    semantic_sampling_start,
)
from lerobot.action_supervision import SIDECAR, load_action_supervision
from lerobot.utils.constants import ACTION, OBS_STATE

from .action_history import command_reference_anchor
from .b2_action_transform import (
    ARM_TELEOP_INACTIVE_NAME,
    TASK_BLOCKED_NAME,
    TASK_COMPLETE_NAME,
    action_schema_kwargs,
    b2_execution_action_names,
    b2_pose_delta_action_names,
    ee_delta_sample_validity,
    ee_delta_transition_validity,
    encode_b2_action_chunk,
    select_dataset_action_supervision,
)
from .ee_reference_contract import EE_ONLY, reference_only

PI05_TRANSFORMED_ACTION_STATS_NAME = "pi05_transformed_action_stats.json"
EE_VALID_TRANSITION_COUNT_KEYS = (
    "ee_active_non_reset_both_endpoints",
    "ee_all_transitions",
)


def _reduce_action_values(values_by_dimension: list[list[np.ndarray]], total_transitions: int) -> dict[str, np.ndarray]:
    """Consume owned column blocks; keep only one reduction copy live at once."""
    quantiles = (.01, .10, .50, .90, .99)
    quantile_names = ("q01", "q10", "q50", "q90", "q99")
    names = ("min", "max", "mean", "std", *quantile_names)
    stats = {name: np.empty(len(values_by_dimension), dtype=np.float32) for name in names}
    stats["count"] = np.asarray([total_transitions], dtype=np.int64)
    for index, parts in enumerate(values_by_dimension):
        logging.info("Transformed-action statistics: reducing column %d/%d",
                     index + 1, len(values_by_dimension))
        values = np.concatenate(parts)
        parts.clear()
        stats["min"][index] = values.min()
        stats["max"][index] = values.max()
        stats["mean"][index] = values.mean(dtype=np.float64)
        stats["std"][index] = values.std(dtype=np.float64)
        # Preserve scalar-quantile float32 interpolation exactly. Partition only
        # this owned copy in place, avoiding another full column allocation.
        for name, quantile in zip(quantile_names, quantiles, strict=True):
            stats[name][index] = np.quantile(values, quantile, overwrite_input=True)
        del values
    return stats


def transformed_action_stats_ee_valid_count(payload: dict[str, Any]) -> int:
    counts = payload["counts"]
    present = [key for key in EE_VALID_TRANSITION_COUNT_KEYS if key in counts]
    if len(present) != 1:
        raise ValueError(f"Expected exactly one EE-valid transition count, got {present}")
    return int(counts[present[0]])


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_transformed_action_stats(payload: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def load_transformed_action_stats(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != "lerobot.pi05.transformed_action_stats" or payload.get("version") != 1:
        raise ValueError(f"Unsupported PI0.5 transformed-action statistics: {path}")
    return payload


def restore_immutable_resume_statistics(
    path, dataset, policy_config, training_config, *, semantic_views,
    semantic_phases, semantic_view_kind_weights, semantic_state_instruction_matrix,
):
    """Reuse locked normalization only for an unchanged immutable training release."""
    if not training_config.resume or training_config.resume_with_updated_dataset or training_config.resume_with_updated_training_objective:
        return None
    return _restore_immutable_statistics(
        path, dataset, policy_config, training_config,
        configuration_path=Path(path).with_name("train_config.json"),
        semantic_views=semantic_views, semantic_phases=semantic_phases,
        semantic_view_kind_weights=semantic_view_kind_weights,
        semantic_state_instruction_matrix=semantic_state_instruction_matrix,
    )


def restore_immutable_initialization_statistics(path, dataset, policy_config, training_config, **semantic):
    """Explicitly reuse completed preprocessing, never optimizer/model/run state."""
    if training_config.resume or training_config.resume_with_updated_dataset or training_config.resume_with_updated_training_objective:
        raise ValueError("Initialization statistics are only for a fresh, unchanged training objective")
    result = _restore_immutable_statistics(
        path, dataset, policy_config, training_config,
        configuration_path=Path(path).with_name("initialization_config.json"), **semantic,
    )
    if result is None:
        raise ValueError("Initialization statistics require an immutable release")
    return result


def _restore_immutable_statistics(
    path, dataset, policy_config, training_config, *, configuration_path,
    semantic_views, semantic_phases, semantic_view_kind_weights, semantic_state_instruction_matrix,
):
    root = Path(dataset.root).resolve()
    if root.parent.parent.name != "release_history" or len(root.name) != 64 or any(c not in "0123456789abcdef" for c in root.name):
        return None
    saved = load_transformed_action_stats(path)
    recorded = saved["dataset"]
    if Path(recorded["root"]).resolve() != root or recorded["repo_id"] != str(dataset.repo_id):
        raise ValueError("Checkpoint statistics immutable dataset identity changed")
    entry_starts = {} if semantic_views is None else {
        f"{episode}/{phase}": start for (episode, phase), start in semantic_views.stage_entry_starts.items()
    }
    if recorded.get("stage_entry_starts", {}) != entry_starts:
        raise ValueError("Checkpoint statistics sampling changed: stage_entry_starts; use an explicit dataset fork")
    expected = {
        "semantic_view_sha256": semantic_views.sha256 if semantic_views is not None else None,
        "semantic_phases": list(semantic_phases or []),
        "semantic_view_kind_weights": dict(semantic_view_kind_weights or {}),
        "semantic_state_instruction_matrix": dict(semantic_state_instruction_matrix or {}),
    }
    for key, value in expected.items():
        if recorded[key] != value:
            raise ValueError(f"Checkpoint statistics provenance changed: {key}")
    previous = json.loads(Path(configuration_path).read_text())
    current = training_config.to_dict()
    if previous["dataset"].get("semantic_task_namespaces", []) != current["dataset"].get("semantic_task_namespaces", []):
        raise ValueError("Checkpoint statistics task namespaces changed")
    if previous["dataset"].get("semantic_task_source_groups", {}) != current["dataset"].get("semantic_task_source_groups", {}):
        raise ValueError("Checkpoint statistics task source groups changed")
    if previous["seed"] != current["seed"]:
        raise ValueError("Checkpoint statistics split seed changed")
    for key in (
        "episodes", "eval_split", "random_semantic_view", "semantic_exclude_incomplete_static_starts",
        "semantic_phase_weights", "semantic_source_weights", "semantic_domain_weights", "semantic_instruction_domain_weights",
    ):
        if previous["dataset"][key] != current["dataset"][key]:
            raise ValueError(f"Checkpoint statistics sampling identity changed: {key}")
    if previous["policy"]["chunk_size"] != policy_config.chunk_size:
        raise ValueError("Checkpoint statistics action chunk size changed")
    validate_transformed_action_stats(saved, dataset, policy_config)
    width = len(policy_config.action_feature_names)
    values = saved["stats"][ACTION]
    for key in ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99"):
        array = np.asarray(values[key])
        if array.shape != (width,) or not np.isfinite(array).all():
            raise ValueError(f"Invalid checkpoint normalization statistic: {key}")
    ordered = np.asarray([values[key] for key in ("min", "q01", "q10", "q50", "q90", "q99", "max")])
    if (np.diff(ordered, axis=0) < 0).any() or (np.asarray(values["std"]) < 0).any():
        raise ValueError("Invalid checkpoint normalization ranges")
    count = saved["counts"]["all_transitions"]
    dimensions = np.asarray(saved["counts"]["per_dimension"])
    if count <= 0 or dimensions.shape != (width,) or (dimensions <= 0).any() or values["count"] != [count]:
        raise ValueError("Invalid checkpoint normalization counts")
    transformed_action_stats_ee_valid_count(saved)
    return saved


def is_task_complete_schema_extension(saved: dict[str, Any], measured: dict[str, Any]) -> bool:
    """Return whether measured only appends task_complete to the saved action schema."""
    saved_schema = dict(saved["schema"])
    measured_schema = dict(measured["schema"])
    saved_schema.setdefault("model_ee_frame", "legacy")
    measured_schema.setdefault("model_ee_frame", "legacy")
    saved_names = list(saved_schema.pop("action_names"))
    measured_names = list(measured_schema.pop("action_names"))
    saved_task_complete = bool(saved_schema.pop("include_task_complete", False))
    measured_task_complete = bool(measured_schema.pop("include_task_complete", False))
    return (
        not saved_task_complete
        and measured_task_complete
        and measured_names == [*saved_names, TASK_COMPLETE_NAME]
        and saved_schema == measured_schema
    )


def transformed_action_schemas_equal(saved: dict[str, Any], measured: dict[str, Any], *, allow_ee_source_update: bool = False, allow_ee_reference_fallback_update: bool = False, allow_ee_reference_input_update: bool = False) -> bool:
    """Compare schemas after the explicit pre-task-blocked metadata migration."""
    saved_schema = dict(saved["schema"])
    measured_schema = dict(measured["schema"])
    saved_schema.setdefault("model_ee_frame", "legacy")
    measured_schema.setdefault("model_ee_frame", "legacy")
    saved_schema.setdefault("include_task_blocked", False)
    measured_schema.setdefault("include_task_blocked", False)
    saved_schema.setdefault("ee_reference_fallback", "physical_state_v0")
    measured_schema.setdefault("ee_reference_fallback", "physical_state_v0")
    if allow_ee_reference_input_update:
        if measured_schema.get("ee_reference_input_mode") != EE_ONLY:
            return False
        for key in ("ee_reference_input_mode", "ee_reference_history_stride", "ee_reference_history_length", "ee_reference_selection"):
            saved_schema[key] = measured_schema[key]
    if allow_ee_reference_fallback_update and saved_schema["ee_reference_fallback"] != measured_schema["ee_reference_fallback"]:
        if (saved_schema["ee_reference_fallback"] != "physical_state_v0"
                or measured_schema["ee_reference_fallback"] != "supervision_mount_v1"
                or saved_schema.get("z1_representation") != "ee_state_delta"
                or saved_schema.get("ee_supervision_source") != measured_schema.get("ee_supervision_source")):
            return False
        saved_schema["ee_reference_fallback"] = "supervision_mount_v1"
    if allow_ee_source_update:
        old = saved_schema.get('ee_supervision_source', 'control_action')
        new = measured_schema.get('ee_supervision_source', 'control_action')
        if old not in {'control_action', 'recorded_action'} or new not in {'control_action', 'recorded_action'}:
            return False
        saved_schema['ee_supervision_source'] = new
        measured_schema['ee_supervision_source'] = new
    return saved_schema == measured_schema


def is_task_status_schema_extension(saved: dict[str, Any], measured: dict[str, Any]) -> bool:
    """Allow resume to append complete and/or blocked flow channels only."""
    saved_schema = dict(saved["schema"])
    measured_schema = dict(measured["schema"])
    saved_schema.setdefault("model_ee_frame", "legacy")
    measured_schema.setdefault("model_ee_frame", "legacy")
    saved_names = list(saved_schema.pop("action_names"))
    measured_names = list(measured_schema.pop("action_names"))
    appended: list[str] = []
    for key, name in (
        ("include_task_complete", TASK_COMPLETE_NAME),
        ("include_task_blocked", TASK_BLOCKED_NAME),
    ):
        old = bool(saved_schema.pop(key, False))
        new = bool(measured_schema.pop(key, False))
        if old and not new:
            return False
        if new and not old:
            appended.append(name)
    return bool(appended) and measured_names == [*saved_names, *appended] and saved_schema == measured_schema


def validate_transformed_action_stats(payload: dict[str, Any], dataset, config) -> None:
    path = Path(dataset.root) / SIDECAR
    supervision_hash = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    if payload['dataset'].get('action_supervision_sha256') != supervision_hash:
        raise ValueError('Transformed statistics expert supervision changed')
    dataset_record = payload["dataset"]
    expected_dataset = {
        "num_frames": int(dataset.num_frames),
        "num_episodes": int(dataset.num_episodes),
        "fps": float(dataset.meta.fps),
    }
    for key, expected in expected_dataset.items():
        if dataset_record.get(key) != expected:
            raise ValueError(
                f"Transformed-action statistics dataset mismatch for {key}: "
                f"saved={dataset_record.get(key)!r}, current={expected!r}"
            )
    saved_schema = payload["schema"]
    if saved_schema.get("ee_reference_fallback", "physical_state_v0") != getattr(config, "ee_reference_fallback", "physical_state_v0"):
        raise ValueError("Transformed-action statistics EE fallback semantics mismatch")
    if (getattr(config, "ee_reference_fallback", "physical_state_v0") == "supervision_mount_v1"
            and config.z1_action_representation == "ee_state_delta" and config.ee_supervision_source == "recorded_action"):
        from lerobot.utils.command_reference import EpisodeCommandReference
        if dataset_record.get("command_reference_mounts_sha256") != EpisodeCommandReference(dataset).metadata_sha256:
            raise ValueError("Command reference mount metadata changed")
    reference = getattr(config, "ee_delta_reference", "current_state")
    if saved_schema.get("ee_delta_reference", "current_state") != reference:
        raise ValueError("Transformed-action statistics EE delta reference mismatch")
    expected_stride = round(float(dataset.meta.fps)/float(config.control_frequency_hz)) if reference_only(config) else getattr(config, "state_history_frame_stride", None)
    expected_length = 1 if reference_only(config) else getattr(config, "state_num_frames", 1) - 1
    expected_selection = "previous_active_else_state_v1" if reference_only(config) else "last_valid_visible_v1"
    if saved_schema.get("ee_reference_input_mode", "legacy_history") != getattr(config, "ee_reference_input_mode", "legacy_history"):
        raise ValueError("Transformed-action statistics input protocol mismatch")
    if reference == "previous_command" and saved_schema.get("ee_reference_history_stride") != expected_stride:
        raise ValueError("Transformed-action statistics EE reference sampling interval mismatch")
    if reference == "previous_command" and (
        saved_schema.get("ee_reference_selection") != expected_selection
        or saved_schema.get("ee_reference_history_length") != expected_length
    ):
        raise ValueError("Transformed-action statistics EE reference history selection mismatch")
    adapter = getattr(getattr(dataset, "reader", None), "ee_frame_adapter", None)
    saved_frame_hash = payload["dataset"].get("ee_frames_sha256")
    if saved_frame_hash is not None and (adapter is None or saved_frame_hash != adapter.metadata_sha256):
        raise ValueError("Dataset recording tool-axis metadata changed")
    if saved_schema.get("model_ee_frame", "legacy") != (config.model_ee_frame or "legacy"):
        raise ValueError("Transformed-action statistics use a different model EE frame")
    for key, expected in action_schema_kwargs(config).items():
        actual = saved_schema.get(key, False) if key == "include_task_blocked" else saved_schema.get(key)
        if actual != expected:
            raise ValueError(
                f"Transformed-action statistics schema mismatch for {key}: "
                f"saved={saved_schema.get(key)!r}, current={expected!r}"
            )
    for key in (
        "ee_target_dataset_semantics",
        "ee_delta_supervision_mode",
        "gripper_target_representation",
        "ee_supervision_source",
    ):
        expected = getattr(config, key)
        if saved_schema.get(key) != expected:
            raise ValueError(
                f"Transformed-action statistics schema mismatch for {key}: "
                f"saved={saved_schema.get(key)!r}, current={expected!r}"
            )
    if float(saved_schema["control_frequency_hz"]) != float(config.control_frequency_hz):
        raise ValueError("Transformed-action statistics control frequency does not match the policy")
    if list(saved_schema["action_names"]) != list(config.action_feature_names):
        raise ValueError("Transformed-action statistics action names do not match the policy")


def assert_transformed_action_stats_equal(saved: dict[str, Any], measured: dict[str, Any]) -> None:
    if not transformed_action_schemas_equal(saved, measured) or saved["counts"] != _jsonable(
        measured["counts"]
    ):
        raise ValueError("Checkpoint transformed-action statistics provenance does not match the dataset")
    saved_stats = saved["stats"][ACTION]
    measured_stats = measured["stats"][ACTION]
    if saved_stats.keys() != measured_stats.keys():
        raise ValueError("Checkpoint transformed-action statistics fields do not match the measured fields")
    for name in saved_stats:
        if not np.array_equal(np.asarray(saved_stats[name]), np.asarray(measured_stats[name])):
            raise ValueError(
                f"Checkpoint transformed-action statistic {name!r} does not match a fresh episode traversal"
            )


def _episode_arrays(dataset):
    columns = [ACTION, "episode_index", "frame_index"]
    use_global_pose = bool(dataset.meta.features.get(OBS_STATE))
    if use_global_pose:
        columns.append(OBS_STATE)
    table = dataset.hf_dataset.select_columns(columns).with_format("numpy")

    current_episode: int | None = None
    action_parts: list[np.ndarray] = []
    state_parts: list[np.ndarray] = []
    frame_parts: list[np.ndarray] = []
    for batch in table.iter(batch_size=65_536):
        episode_indices = np.asarray(batch["episode_index"], dtype=np.int64)
        actions = np.asarray(batch[ACTION], dtype=np.float32)
        frames = np.asarray(batch["frame_index"], dtype=np.int64)
        states = np.asarray(batch[OBS_STATE], dtype=np.float32) if OBS_STATE in batch else None
        start = 0
        while start < len(episode_indices):
            episode = int(episode_indices[start])
            end = start + 1
            while end < len(episode_indices) and int(episode_indices[end]) == episode:
                end += 1
            if current_episode is not None and episode != current_episode:
                yield (
                    current_episode,
                    np.concatenate(frame_parts),
                    np.concatenate(action_parts),
                    (np.concatenate(state_parts) if state_parts else None),
                )
                action_parts = []
                state_parts = []
                frame_parts = []
            current_episode = episode
            action_parts.append(actions[start:end])
            frame_parts.append(frames[start:end])
            if states is not None:
                state_parts.append(states[start:end])
            start = end
    if current_episode is not None:
        yield (
            current_episode,
            np.concatenate(frame_parts),
            np.concatenate(action_parts),
            np.concatenate(state_parts) if state_parts else None,
        )


def _semantic_start_frames(
    catalog: SemanticViewCatalog,
    episode_index: int,
    episode_length: int,
    phases: list[str],
    state_instruction_matrix=None,
    view_kind_weights=None,
) -> np.ndarray:
    selected = [segment for segment in catalog.segments.get(episode_index, ()) if segment.phase in phases]
    if not selected:
        return np.empty(0, dtype=np.int64)
    starts = np.concatenate(
        [
            np.arange(semantic_sampling_start(catalog, episode_index, segment),
                      min(segment.frame_stop, episode_length), dtype=np.int64)
            for segment in selected
        ]
    )
    # Entry ranges may overlap the preceding physical stage intentionally.
    starts = np.unique(starts)
    return np.asarray(
        [
            frame
            for frame in starts
            if any(
                view.weight
                * (1.0 if state_instruction_matrix else _view_kind_weight(view_kind_weights, view.view_kind))
                > 0
                for view in semantic_sample_views(
                    catalog, episode_index, int(frame), state_instruction_matrix
                )
            )
        ],
        dtype=np.int64,
    )


def compute_transformed_action_stats(
    dataset,
    config,
    *,
    semantic_views: SemanticViewCatalog | None = None,
    semantic_phases: list[str] | None = None,
    semantic_view_kind_weights: dict[str, float] | None = None,
    semantic_state_instruction_matrix: dict[str, dict[str, dict[str, str]]] | None = None,
) -> dict[str, Any]:
    """Traverse continuous episodes and measure statistics after the configured action transform."""
    if not config.io_schema_resolved:
        raise ValueError("Transformed B2+Z1 statistics require a resolved PI0.5 I/O schema")
    if config.action_dt_seconds is None or config.control_frequency_hz is None:
        raise ValueError("PI0.5 action timing must be resolved before transformed statistics are computed")
    dataset_fps = float(dataset.meta.fps)
    action_supervision = load_action_supervision(dataset.root)
    stride_float = dataset_fps / float(config.control_frequency_hz)
    stride = round(stride_float)
    if stride < 1 or abs(stride - stride_float) > 1e-6:
        raise ValueError(
            "Exact transformed statistics require the model interval to be an integer number of dataset frames: "
            f"dataset_fps={dataset_fps}, control_frequency_hz={config.control_frequency_hz}"
        )

    schema = action_schema_kwargs(config)
    reference_geometry = None
    if (getattr(config, "ee_reference_fallback", "physical_state_v0") == "supervision_mount_v1"
            and config.z1_action_representation == "ee_state_delta" and config.ee_supervision_source == "recorded_action"):
        from lerobot.utils.command_reference import EpisodeCommandReference
        reference_geometry = EpisodeCommandReference(dataset)
    name_fn = (
        b2_pose_delta_action_names
        if config.b2_action_representation == "pose_delta"
        else b2_execution_action_names
    )
    action_names = name_fn(list(config.dataset_action_feature_names[:16]), **schema)
    if action_names is None:
        raise ValueError("Resolved PI0.5 schema has no model action names")
    values_by_dimension: list[list[np.ndarray]] = [[] for _ in action_names]
    counts_by_dimension = np.zeros(len(action_names), dtype=np.int64)
    total_transitions = 0
    ee_valid_transitions = 0
    ee_indices = [i for i, name in enumerate(action_names) if name.startswith("height_invariant_ee_")]

    if semantic_views is not None:
        if not semantic_phases:
            raise ValueError("semantic transformed-action statistics require selected phases")
        if not semantic_state_instruction_matrix:
            enabled_kinds = {
                name for name, weight in (semantic_view_kind_weights or {}).items() if weight > 0
            }
            if enabled_kinds != {"primary"}:
                raise ValueError(
                    "Exact transformed-action statistics for legacy filtering require only the primary view"
                )

    def apply_semantics(
        raw: torch.Tensor,
        episode_index: int,
        start_frames: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray]:
        if semantic_views is None:
            return raw, start_frames
        chunks, starts = [], []
        candidates = [
            tuple(
                view.canonical_intent
                for view in semantic_sample_views(
                    semantic_views, episode_index, int(frame), semantic_state_instruction_matrix
                )
                if view.weight
                * (
                    1.0
                    if semantic_state_instruction_matrix
                    else _view_kind_weight(semantic_view_kind_weights, view.view_kind)
                )
                > 0
            )
            for frame in start_frames
        ]
        for intent in dict.fromkeys(
            intent for candidates_for_frame in candidates for intent in candidates_for_frame
        ):
            mask = np.asarray([intent in values for values in candidates])
            selected_starts = start_frames[mask]
            batch = {
                ACTION: raw[torch.from_numpy(mask)].clone(),
                "episode_index": torch.full((int(mask.sum()),), episode_index, dtype=torch.long),
                "frame_index": torch.from_numpy(selected_starts),
                "index": torch.from_numpy(selected_starts),
                "semantic_sampling_intent": [intent] * int(mask.sum()),
            }
            apply_semantic_views_to_batch(
                batch,
                semantic_views,
                step=0,
                seed=0,
                randomize=False,
                view_kind_weights=semantic_view_kind_weights,
                state_instruction_matrix=semantic_state_instruction_matrix,
            )
            chunks.append(batch[ACTION])
            starts.append(selected_starts)
        return torch.cat(chunks), np.concatenate(starts)

    def accumulate(transformed: torch.Tensor, ee_valid: torch.Tensor, target_valid=None) -> None:
        nonlocal total_transitions, ee_valid_transitions
        transformed_np = transformed.reshape(-1, transformed.shape[-1]).numpy()
        ee_valid_np = ee_valid.reshape(-1).numpy()
        if target_valid is not None:
            keep = target_valid.reshape(-1).numpy()
            transformed_np, ee_valid_np = transformed_np[keep], ee_valid_np[keep]
        total_transitions += len(transformed_np)
        ee_valid_transitions += int(ee_valid_np.sum())
        for index in range(len(action_names)):
            selected = transformed_np[ee_valid_np, index] if index in ee_indices else transformed_np[:, index]
            if selected.size:
                # Column views otherwise retain the entire transformed matrix,
                # including sibling columns, until every reduction has finished.
                values_by_dimension[index].append(np.ascontiguousarray(selected, dtype=np.float32))
                counts_by_dimension[index] += selected.size

    for processed, (episode_index, frame_indices, actions_np, states_np) in enumerate(_episode_arrays(dataset), 1):
        if processed == 1 or processed % 500 == 0:
            logging.info("Transformed-action statistics: episode %d/%d, accumulated %d window points",
                         processed, dataset.num_episodes, total_transitions)
        adapter = getattr(getattr(dataset, "reader", None), "ee_frame_adapter", None)
        if adapter is not None:
            actions_np = adapter.feature(actions_np, ACTION, episode_index)
            if states_np is not None:
                states_np = adapter.feature(states_np, OBS_STATE, episode_index)
        if len(actions_np) <= stride:
            continue
        if frame_indices[0] != 0 or not np.all(np.diff(frame_indices) == 1):
            raise ValueError(
                f"Episode {episode_index} is not a continuous frame sequence: "
                f"first={frame_indices[0]}, last={frame_indices[-1]}, rows={len(frame_indices)}"
            )
        needs_full_chunk = (
            config.b2_action_representation == "pose_delta"
            or config.z1_action_representation == "ee_state_delta"
        )
        supervision = action_supervision.get(episode_index)
        if needs_full_chunk:
            action_count = config.chunk_size + int(config.z1_action_representation == "ee_delta")
            last_offset = (action_count - 1) * stride
            num_starts = len(actions_np) if supervision is not None else len(actions_np) - last_offset
            if num_starts <= 0:
                continue
            eligible_starts = (
                _semantic_start_frames(
                    semantic_views,
                    episode_index,
                    num_starts,
                    semantic_phases or [],
                    semantic_state_instruction_matrix,
                    semantic_view_kind_weights,
                )
                if semantic_views is not None
                else np.arange(num_starts, dtype=np.int64)
            )
            if supervision is not None:
                eligible_starts = np.asarray([frame for frame in eligible_starts
                    if supervision.stop(int(frame)) is not None], dtype=np.int64)
            if not len(eligible_starts):
                continue
            offsets = np.arange(action_count, dtype=np.int64) * stride
            for batch_start in range(0, len(eligible_starts), 2048):
                starts = eligible_starts[batch_start : batch_start + 2048]
                indices = starts[:, None] + offsets[None, :]
                if supervision is not None:
                    stops = np.asarray([supervision.stop(int(frame)) for frame in starts])
                    indices = np.minimum(indices, stops[:, None]-1)
                raw = torch.from_numpy(actions_np[indices])
                raw, starts = apply_semantics(raw, episode_index, starts)
                is_pad = None
                if supervision is not None:
                    stops = np.asarray([supervision.stop(int(frame)) for frame in starts])
                    is_pad = torch.from_numpy(starts[:, None]+offsets[None, :] >= stops[:, None])
                raw = select_dataset_action_supervision(raw, source=config.ee_supervision_source)
                ee_state_anchor = None
                if config.z1_action_representation == "ee_state_delta":
                    if states_np is None or not config.ee_state_anchor_indices:
                        raise ValueError("ee_state_delta statistics require resolved EE state indices")
                    ee_state_anchor = torch.from_numpy(states_np[starts][:, config.ee_state_anchor_indices])
                    if reference_geometry is not None:
                        from lerobot.utils.command_reference import command_space_state
                        source_names = dataset.meta.features["observation.state"]["names"]
                        rp = [source_names.index(name) for name in ("b2_trunk_roll", "b2_trunk_pitch")]
                        ee_state_anchor = command_space_state(
                            ee_state_anchor, torch.from_numpy(states_np[starts][:, rp]),
                            torch.from_numpy(np.broadcast_to(reference_geometry.deltas[episode_index], (len(starts), 3)).copy()))
                    if getattr(config, "ee_delta_reference", "current_state") == "previous_command":
                        history_offsets = np.arange(1 if reference_only(config) else config.state_num_frames - 1, 0, -1)
                        previous = starts[:, None] - history_offsets[None, :] * (stride if reference_only(config) else config.state_history_frame_stride)
                        historical = select_dataset_action_supervision(
                            torch.from_numpy(actions_np[np.maximum(previous, 0)]),
                            source=config.ee_supervision_source,
                        )
                        valid = torch.from_numpy(previous >= 0)
                        if reference_only(config) or config.action_history_ee_semantics in {"active_only_v1", "mode_reset_target_v2"}:
                            valid = valid & (historical[..., 3:5] < .5).all(dim=-1)
                        ee_state_anchor = command_reference_anchor(ee_state_anchor, historical[..., 5:14], valid)
                transformed = encode_b2_action_chunk(
                    raw,
                    dt=float(config.action_dt_seconds),
                    is_pad=is_pad,
                    ee_state_anchor=ee_state_anchor,
                    **schema,
                )
                valid = ee_delta_sample_validity(
                    raw,
                    is_pad,
                    representation=config.z1_action_representation,
                    supervision_mode=config.ee_delta_supervision_mode,
                )
                target_valid = None if is_pad is None else ~is_pad
                if target_valid is not None and config.z1_action_representation == 'ee_delta':
                    target_valid = target_valid[:, :-1] & target_valid[:, 1:]
                accumulate(transformed, valid, target_valid)
            continue
        source = torch.from_numpy(actions_np[:-stride])
        target = torch.from_numpy(actions_np[stride:])
        pairs = torch.stack((source, target), dim=1)
        starts = np.arange(len(pairs), dtype=np.int64)
        if semantic_views is not None:
            starts = _semantic_start_frames(
                semantic_views,
                episode_index,
                len(pairs),
                semantic_phases or [],
                semantic_state_instruction_matrix,
                semantic_view_kind_weights,
            )
            if not len(starts):
                continue
            pairs = pairs[torch.from_numpy(starts)]
            pairs, starts = apply_semantics(pairs, episode_index, starts)
        if supervision is not None:
            keep = np.asarray([supervision.stop(int(frame)) is not None
                and frame+stride < supervision.stop(int(frame)) for frame in starts])
            if not keep.any():
                continue
            pairs = pairs[torch.from_numpy(keep)]
        pairs = select_dataset_action_supervision(
            pairs,
            source=config.ee_supervision_source,
        )
        transformed = encode_b2_action_chunk(
            pairs,
            dt=float(config.action_dt_seconds),
            **schema,
        ).squeeze(1)
        if transformed.shape[-1] != len(action_names):
            raise ValueError(
                f"Transformed action width {transformed.shape[-1]} does not match names {len(action_names)}"
            )
        ee_valid = ee_delta_transition_validity(
            pairs,
            supervision_mode=config.ee_delta_supervision_mode,
        ).squeeze(1)
        accumulate(transformed, ee_valid)

    if total_transitions == 0 or any(count == 0 for count in counts_by_dimension):
        raise ValueError(
            f"Insufficient continuous transitions for transformed statistics: total={total_transitions}, "
            f"counts={counts_by_dimension.tolist()}"
        )

    logging.info("Transformed-action statistics: traversal complete, reducing %d window points", total_transitions)
    stats = _reduce_action_values(values_by_dimension, total_transitions)

    categorical_names = {ARM_TELEOP_INACTIVE_NAME, "arm_reset", TASK_COMPLETE_NAME, TASK_BLOCKED_NAME}
    for index, name in enumerate(action_names):
        if name in categorical_names:
            for key in ("min", "q01", "q10"):
                stats[key][index] = 0.0
            for key in ("max", "q90", "q99"):
                stats[key][index] = 1.0
            stats["mean"][index] = 0.5
            stats["std"][index] = 0.5
        elif name == "gripper_target" and config.gripper_target_representation == "binary_position":
            low = float(stats["min"][index])
            high = float(stats["max"][index])
            if not low < high:
                raise ValueError("gripper_target must contain both physical classes")
            for key in ("min", "q01", "q10"):
                stats[key][index] = low
            for key in ("max", "q90", "q99"):
                stats[key][index] = high
            stats["mean"][index] = (low + high) * 0.5
            stats["std"][index] = (high - low) * 0.5

    return {
        "format": "lerobot.pi05.transformed_action_stats",
        "version": 1,
        "dataset": {
            **({'action_supervision_sha256': hashlib.sha256((Path(dataset.root)/SIDECAR).read_bytes()).hexdigest()}
               if (Path(dataset.root)/SIDECAR).exists() else {}),
            **({"command_reference_mounts_sha256": reference_geometry.metadata_sha256}
               if reference_geometry is not None else {}),
            **({"ee_frames_sha256": dataset.reader.ee_frame_adapter.metadata_sha256}
               if getattr(getattr(dataset, "reader", None), "ee_frame_adapter", None) is not None else {}),
            "root": str(dataset.root),
            "repo_id": str(dataset.repo_id),
            "num_frames": int(dataset.num_frames),
            "num_episodes": int(dataset.num_episodes),
            "fps": dataset_fps,
            "semantic_view_sha256": semantic_views.sha256 if semantic_views is not None else None,
            "semantic_phases": list(semantic_phases or []),
            "semantic_view_kind_weights": dict(semantic_view_kind_weights or {}),
            "semantic_state_instruction_matrix": dict(semantic_state_instruction_matrix or {}),
            "stage_entry_starts": {} if semantic_views is None else {
                f"{episode}/{phase}": start for (episode, phase), start in semantic_views.stage_entry_starts.items()
            },
        },
        "schema": {
            **schema,
            **({"ee_reference_fallback": config.ee_reference_fallback}
               if getattr(config, "ee_reference_fallback", "physical_state_v0") != "physical_state_v0" else {}),
            **({"ee_delta_reference": config.ee_delta_reference,
                "ee_reference_history_stride": stride if reference_only(config) else config.state_history_frame_stride,
                "ee_reference_history_length": 1 if reference_only(config) else config.state_num_frames - 1,
                "ee_reference_selection": "previous_active_else_state_v1" if reference_only(config) else "last_valid_visible_v1"}
               if getattr(config, "ee_delta_reference", "current_state") == "previous_command" else {}),
            **({"ee_reference_input_mode": EE_ONLY} if reference_only(config) else {}),
            **({"model_ee_frame": config.model_ee_frame} if config.model_ee_frame is not None else {}),
            "ee_target_dataset_semantics": config.ee_target_dataset_semantics,
            "ee_delta_supervision_mode": config.ee_delta_supervision_mode,
            "gripper_target_representation": config.gripper_target_representation,
            "ee_supervision_source": config.ee_supervision_source,
            "control_frequency_hz": float(config.control_frequency_hz),
            "stride_dataset_frames": stride,
            "action_names": action_names,
        },
        "counts": {
            "all_transitions": total_transitions,
            (
                "ee_active_non_reset_both_endpoints"
                if config.ee_delta_supervision_mode == "active_only"
                else "ee_all_transitions"
            ): ee_valid_transitions,
            "per_dimension": counts_by_dimension,
        },
        "stats": {ACTION: stats},
    }

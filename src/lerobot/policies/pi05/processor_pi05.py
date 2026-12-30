#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from lerobot.configs import FeatureType, NormalizationMode, PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RelativeActionsProcessorStep,
    RenameObservationsProcessorStep,
    TokenizerProcessorStep,
    UnnormalizerProcessorStep,
    policy_action_to_transition,
    transition_to_policy_action,
)
from lerobot.processor.normalize_processor import hotswap_stats
from lerobot.types import EnvTransition, TransitionKey
from lerobot.utils.constants import (
    ACTION,
    OBS_STATE,
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
)

from .action_history import RESET_HISTORY_KEY, RESET_TARGET_NAMES, action_history_schema, command_reference_anchor
from .b2_action_transform import (
    CONTROL_EXTENDED_DATASET_ACTION_NAMES,
    DATASET_ACTION_NAMES,
    EE_DELTA_VALID_KEY,
    TASK_BLOCKED_KEY,
    action_dataset_indices,
    action_schema_kwargs,
    decode_b2_action_chunk,
    ee_delta_sample_validity,
    encode_b2_action_chunk,
    make_pi05_action_stats,
    select_dataset_action_supervision,
)
from .configuration_pi05 import PI05Config
from .ee_reference_contract import LEGACY, command_memory_enabled, command_lookup_frames, reference_only

OBS_ACTION_HISTORY = "observation.action_history"


def _ee_reference_kwargs(config):
    indices = ()
    if config.ee_delta_reference == "previous_command":
        names = action_history_schema(config)[0]
        indices = tuple(names.index(name) for name in DATASET_ACTION_NAMES[5:14])
    geometry = ()
    if (config.ee_reference_fallback == "supervision_mount_v1" and config.ee_supervision_source == "recorded_action"
            and config.z1_action_representation == "ee_state_delta"):
        source = config.dataset_state_feature_names or []
        geometry = tuple(source.index(name) for name in ("b2_trunk_roll", "b2_trunk_pitch"))
    return {"ee_delta_reference": config.ee_delta_reference, "ee_history_anchor_indices": indices,
            "ee_reference_fallback": config.ee_reference_fallback, "ee_reference_roll_pitch_indices": geometry}


def _is_history_normalizer(step):
    # JSON restores the allowlist as a list, while newly built steps use sets.
    return (isinstance(step, NormalizerProcessorStep)
            and set(step.normalize_observation_keys or ()) == {OBS_ACTION_HISTORY})


def validate_action_history_normalizer(config, preprocessor):
    """Fail closed when a saved enabled-input contract lacks matching statistics."""
    if not command_memory_enabled(config):
        return
    matches = [step for step in preprocessor.steps if _is_history_normalizer(step)]
    if len(matches) != 1:
        raise ValueError("Checkpoint requires one action history normalizer")
    normalizer = matches[0]
    names, _, _ = action_history_schema(config)
    if normalizer.features[OBS_ACTION_HISTORY].shape != (len(names),):
        raise ValueError("Saved action history features disagree with its input schema")
    if normalizer.norm_map.get(FeatureType.STATE) == NormalizationMode.IDENTITY:
        return
    stats = normalizer.stats.get(OBS_ACTION_HISTORY)
    if not stats:
        raise ValueError("Checkpoint is missing action history normalization statistics")
    for name, value in stats.items():
        tensor = torch.as_tensor(value)
        if name != "count" and (tensor.ndim > 1 or tensor.numel() != len(names)):
            raise ValueError("Saved action history statistics disagree with its input schema")


def _selected_action_history_stats(
    dataset_stats: dict[str, dict[str, Any]] | None, indices: tuple[int, ...], source_dim: int,
    command_names: tuple[str, ...] = (),
) -> dict[str, dict[str, Any]] | None:
    if dataset_stats is None or ACTION not in dataset_stats:
        return None
    selected: dict[str, Any] = {}
    for name, value in dataset_stats[ACTION].items():
        tensor = torch.as_tensor(value)
        if name != "count" and tensor.ndim > 0:
            if tensor.shape[-1] != source_dim:
                raise ValueError(f"Action history statistics {name} do not match the named dataset schema")
            converted = tensor[..., [max(i, 0) for i in indices]].clone()
            if not converted.is_floating_point():
                converted = converted.float()
            for column, index in enumerate(indices):
                mode = bool(command_names) and command_names[column] in {"arm_teleop_inactive", "arm_reset"}
                if index >= 0 and not mode:
                    continue
                low, high = (0., 1.) if mode else (-math.pi, math.pi)
                if name in {"mean", "q50"}:
                    fixed = (low + high) / 2
                elif name == "std":
                    fixed = (high - low) / 2
                elif name == "min" or (name.startswith("q") and float(name[1:]) < 50):
                    fixed = low
                elif name == "max" or (name.startswith("q") and float(name[1:]) > 50):
                    fixed = high
                else:
                    raise ValueError(f"Unsupported history statistic: {name}")
                converted[..., column] = fixed
            selected[name] = converted if isinstance(value, torch.Tensor) else converted.cpu().numpy()
        else:
            selected[name] = deepcopy(value)
    return {OBS_ACTION_HISTORY: selected}


def _action_history_steps(
    config: PI05Config, dataset_stats: dict[str, dict[str, Any]] | None
) -> tuple[Pi05SplitActionHistoryProcessorStep, NormalizerProcessorStep | None] | tuple[()]:
    needs_reference = config.z1_action_representation == "ee_delta"
    if not command_memory_enabled(config) and not needs_reference:
        return ()
    history_length = command_lookup_frames(config) if command_memory_enabled(config) else 0
    if command_memory_enabled(config):
        _names, indices, source_dim = action_history_schema(config)
    else:
        # Only the historical zero-history reference step uses output switches.
        indices = action_dataset_indices(**{
            key: value for key, value in action_schema_kwargs(config).items()
            if key not in {"representation", "z1_representation",
                           "ee_delta_rotation_representation", "include_task_blocked"}
        })
    ee_validity_enabled = command_memory_enabled(config) and (reference_only(config) or config.action_history_ee_semantics in {
        "active_only_v1", "mode_reset_target_v2"})
    ee_columns = ()
    mode_indices = (3, 4)
    if ee_validity_enabled:
        ee_columns = tuple(i for i, name in enumerate(_names) if name.startswith("height_invariant_ee_"))
        if ee_columns or set(_names) & set(RESET_TARGET_NAMES):
            source_names = config.dataset_action_feature_names or CONTROL_EXTENDED_DATASET_ACTION_NAMES
            mode_indices = tuple(source_names.index(name) for name in ("arm_teleop_inactive", "arm_reset"))
    split = Pi05SplitActionHistoryProcessorStep(
        history_length=history_length,
        target_length=config.chunk_size + int(needs_reference),
        action_indices=indices,
        ee_validity_enabled=ee_validity_enabled,
        ee_columns=ee_columns,
        mode_indices=mode_indices,
        history_names=tuple(_names) if command_memory_enabled(config) else (),
        source_state_names=tuple(config.dataset_state_feature_names or ()),
        ee_reference_input_mode=config.ee_reference_input_mode,
        ee_state_anchor_indices=tuple(config.ee_state_anchor_indices or ()),
        ee_reference_fallback=config.ee_reference_fallback,
        ee_supervision_source=config.ee_supervision_source,
        reset_columns=(tuple((i, RESET_TARGET_NAMES.index(name)) for i, name in enumerate(_names)
                             if name in RESET_TARGET_NAMES) if config.action_history_enabled else ()),
    )
    if not command_memory_enabled(config):
        return split, None
    action_mode = config.normalization_mapping.get(
        FeatureType.ACTION, config.normalization_mapping.get("ACTION")
    )
    normalizer = NormalizerProcessorStep(
        features={OBS_ACTION_HISTORY: PolicyFeature(type=FeatureType.STATE, shape=(len(indices),))},
        norm_map={FeatureType.STATE: action_mode},
        stats=_selected_action_history_stats(dataset_stats, indices, source_dim,
            _names if config.action_history_ee_semantics == "mode_reset_target_v2" else ()),
        normalize_observation_keys={OBS_ACTION_HISTORY},
    )
    return split, normalizer


@ProcessorStepRegistry.register(name="pi05_split_action_history_processor")
@dataclass
class Pi05SplitActionHistoryProcessorStep(ProcessorStep):
    history_length: int
    target_length: int
    action_indices: tuple[int, ...]
    ee_validity_enabled: bool = False
    ee_columns: tuple[int, ...] = ()
    mode_indices: tuple[int, ...] = (3, 4)
    reset_columns: tuple[tuple[int, int], ...] = ()
    history_names: tuple[str, ...] = ()
    source_state_names: tuple[str, ...] = ()
    ee_reference_input_mode: str = LEGACY
    ee_state_anchor_indices: tuple[int, ...] = ()
    ee_reference_fallback: str = "physical_state_v0"
    ee_supervision_source: str = "control_action"

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        action = transition.get(TransitionKey.ACTION)
        if action is None:
            return transition
        if not isinstance(action, torch.Tensor):
            raise ValueError(f"Action history expects a tensor action, got {type(action)}")
        expected = self.history_length + self.target_length
        if action.ndim < 2 or action.shape[-2] != expected:
            raise ValueError(
                f"Expected {expected} action samples ({self.history_length} history + "
                f"{self.target_length} targets), got {tuple(action.shape)}"
            )

        new_transition = transition.copy()
        if self.history_length:
            observations = dict(new_transition.get(TransitionKey.OBSERVATION, {}) or {})
            observations[OBS_ACTION_HISTORY] = action[..., : self.history_length,
                                                      [max(i, 0) for i in self.action_indices]]
            new_transition[TransitionKey.OBSERVATION] = observations
        new_transition[TransitionKey.ACTION] = action[..., self.history_length :, :]

        complementary = dict(new_transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {})
        if self.history_length and self.ee_validity_enabled:
            feature_pad = torch.zeros_like(observations[OBS_ACTION_HISTORY], dtype=torch.bool)
            if self.ee_columns:
                modes = action[..., : self.history_length, list(self.mode_indices)]
                unavailable = (modes >= 0.5).any(dim=-1)
                feature_pad[..., list(self.ee_columns)] = unavailable[..., None]
            if self.reset_columns:
                targets = observations.pop(RESET_HISTORY_KEY)
                target_pad = complementary.pop(RESET_HISTORY_KEY + "_is_pad")
                if targets.shape != (*action.shape[:-2], self.history_length, 6) or target_pad.shape != targets.shape[:-1]:
                    raise ValueError("Reset target history does not match command history")
                reset_mode = action[..., :self.history_length, self.mode_indices[1]] >= .5
                inactive_mode = action[..., :self.history_length, self.mode_indices[0]] >= .5
                unavailable = target_pad.bool() | ~reset_mode | inactive_mode
                for column, joint in self.reset_columns:
                    observations[OBS_ACTION_HISTORY][..., column] = targets[..., joint]
                    feature_pad[..., column] = unavailable
                new_transition[TransitionKey.OBSERVATION] = observations
            complementary[f"{OBS_ACTION_HISTORY}_feature_is_pad"] = feature_pad
        pad_key = f"{ACTION}_is_pad"
        from lerobot.action_supervision import MASK_KEY, COMPLETION_MASK_KEY

        if MASK_KEY in complementary:
            complementary[MASK_KEY] = complementary[MASK_KEY][..., self.history_length :]
        if COMPLETION_MASK_KEY in complementary:
            complementary[COMPLETION_MASK_KEY] = complementary[COMPLETION_MASK_KEY][..., self.history_length :]
        if pad_key in complementary:
            combined_pad = complementary[pad_key]
            if self.history_length:
                complementary[f"{OBS_ACTION_HISTORY}_is_pad"] = combined_pad[..., : self.history_length]
            complementary[pad_key] = combined_pad[..., self.history_length :]
        if self.history_length and reference_only(self):
            history = observations[OBS_ACTION_HISTORY].clone()
            ee = [i for i, name in enumerate(self.history_names) if name.startswith("height_invariant_ee_")]
            if len(ee) != 9 or len(self.ee_state_anchor_indices) != 9 or self.history_length != 1:
                raise ValueError("EE-only reference requires one slot and a resolved 9D measured EE state")
            state = observations[OBS_STATE]
            current = state[..., -1, :] if state.ndim == history.ndim else state
            measured = current[..., list(self.ee_state_anchor_indices)]
            if self.ee_reference_fallback == "supervision_mount_v1" and self.ee_supervision_source == "recorded_action":
                from lerobot.utils.command_reference import MOUNT_DELTA_KEY, command_space_state
                rp = [self.source_state_names.index(name) for name in ("b2_trunk_roll", "b2_trunk_pitch")]
                measured = command_space_state(measured, current[..., rp], observations[MOUNT_DELTA_KEY].to(measured))
            feature_key = f"{OBS_ACTION_HISTORY}_feature_is_pad"
            feature_pad = complementary[feature_key]
            history_pad = complementary[f"{OBS_ACTION_HISTORY}_is_pad"]
            unavailable = history_pad[..., -1].bool() | feature_pad[..., -1, ee].any(dim=-1)
            history[..., -1, ee] = torch.where(unavailable[..., None], measured, history[..., -1, ee])
            feature_pad = torch.ones_like(history, dtype=torch.bool)
            feature_pad[..., ee] = False
            complementary[feature_key] = feature_pad
            complementary[f"{OBS_ACTION_HISTORY}_is_pad"] = torch.zeros_like(history_pad,dtype=torch.bool)
            observations[OBS_ACTION_HISTORY] = history
        new_transition[TransitionKey.COMPLEMENTARY_DATA] = complementary
        return new_transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features

    def get_config(self) -> dict[str, Any]:
        return {
            "history_length": self.history_length,
            "target_length": self.target_length,
            "action_indices": list(self.action_indices),
            "ee_validity_enabled": self.ee_validity_enabled,
            "ee_columns": list(self.ee_columns),
            "mode_indices": list(self.mode_indices),
            "reset_columns": [list(pair) for pair in self.reset_columns],
            "history_names": list(self.history_names),
            "source_state_names": list(self.source_state_names),
            "ee_reference_input_mode": self.ee_reference_input_mode,
            "ee_state_anchor_indices": list(self.ee_state_anchor_indices),
            "ee_reference_fallback": self.ee_reference_fallback,
            "ee_supervision_source": self.ee_supervision_source,
        }


@ProcessorStepRegistry.register(name="pi05_action_representation_processor")
@dataclass
class Pi05ActionRepresentationProcessorStep(ProcessorStep):
    """Convert stored controls to/from the configured model representation."""

    # Deliberately has no implicit fallback: this comes from the configured
    # model control frequency and is persisted for inference.
    dt: float
    inverse: bool = False
    include_task_complete: bool = True
    include_task_blocked: bool = False
    representation: str = "velocity"
    z1_representation: str = "ee_delta"
    ee_delta_rotation_representation: str = "rot6d"
    ee_delta_supervision_mode: str = "all"
    ee_supervision_source: str = "control_action"
    ee_state_anchor_indices: tuple[int, ...] = ()
    ee_history_anchor_indices: tuple[int, ...] = ()
    ee_delta_reference: str = "current_state"
    ee_reference_fallback: str = "physical_state_v0"
    ee_reference_roll_pitch_indices: tuple[int, ...] = ()
    predict_arm_teleop_inactive: bool = True
    predict_arm_reset: bool = True
    predict_ee_pose: bool = True
    predict_gripper: bool = True
    state_indices: tuple[int, ...] = ()
    state_history_length: int = 1
    keep_state_history: bool = False
    supervise_terminal_static_padding: bool = True

    @staticmethod
    def _terminal_static_padding(
        action: torch.Tensor, is_pad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize and supervise a legal terminal hold in right-padding."""
        if action.shape[:-1] != is_pad.shape:
            raise ValueError(
                f"Action/padding shapes do not align: action={tuple(action.shape)}, "
                f"is_pad={tuple(is_pad.shape)}"
            )
        if action.shape[-1] < 5:
            raise ValueError("Terminal hold detection requires B2 velocity and arm-mode channels")
        result_action = action.clone()
        result = is_pad.to(dtype=torch.bool).clone()
        flat_action = result_action.reshape(-1, action.shape[-2], action.shape[-1])
        flat_pad = result.reshape(-1, result.shape[-1])
        inactive_index = DATASET_ACTION_NAMES.index("arm_teleop_inactive")
        reset_index = DATASET_ACTION_NAMES.index("arm_reset")
        task_complete_index = DATASET_ACTION_NAMES.index("task_complete")
        for row_action, row_pad in zip(flat_action, flat_pad, strict=True):
            padded = torch.nonzero(row_pad, as_tuple=False).flatten()
            if len(padded) == 0:
                continue
            first_pad = int(padded[0])
            if first_pad == 0 or not bool(row_pad[first_pad:].all()):
                continue
            final = row_action[first_pad - 1]
            explicitly_complete = (
                row_action.shape[-1] > task_complete_index
                and bool(final[task_complete_index] >= 0.5)
            )
            legal_hold = (
                bool(torch.all(torch.abs(final[:3]) <= 1.0e-6))
                and (bool(final[inactive_index] >= 0.5) or explicitly_complete)
                and bool(final[reset_index] < 0.5)
            )
            if legal_hold:
                row_action[first_pad:] = final
                row_action[first_pad:, :3] = 0.0
                row_action[first_pad:, inactive_index] = 1.0
                row_action[first_pad:, reset_index] = 0.0
                if explicitly_complete:
                    row_action[first_pad:, task_complete_index] = 1.0
                row_pad[first_pad:] = False
        return result_action, result

    @staticmethod
    def _terminal_static_padding_mask(action: torch.Tensor, is_pad: torch.Tensor) -> torch.Tensor:
        """Return the supervised-padding mask without exposing rewritten actions."""
        _, result = Pi05ActionRepresentationProcessorStep._terminal_static_padding(
            action, is_pad
        )
        return result

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        new_transition = transition.copy()
        action = transition.get(TransitionKey.ACTION)
        if action is not None and not isinstance(action, torch.Tensor):
            raise ValueError(f"B2 action schema expects a tensor action, got {type(action)}")
        if not self.inverse and action is not None:
            complementary = dict(new_transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {})
            pad_key = f"{ACTION}_is_pad"
            is_pad = complementary.get(pad_key)
            if self.supervise_terminal_static_padding and is_pad is not None:
                if not isinstance(is_pad, torch.Tensor):
                    raise ValueError(f"{pad_key} must be a tensor, got {type(is_pad)}")
                action, is_pad = self._terminal_static_padding(action, is_pad)
                complementary[pad_key] = is_pad
                new_transition[TransitionKey.COMPLEMENTARY_DATA] = complementary
            from lerobot.action_supervision import MASK_KEY

            if MASK_KEY in complementary:
                # Ownership exclusion is not terminal padding: generated static
                # tails must never re-enable model/handoff supervision.
                excluded = complementary[MASK_KEY].bool()
                is_pad = excluded if is_pad is None else is_pad.bool() | excluded
                complementary[pad_key] = is_pad
                new_transition[TransitionKey.COMPLEMENTARY_DATA] = complementary
            action = select_dataset_action_supervision(
                action,
                source=self.ee_supervision_source,
            )
        ee_state_anchor = None
        if not self.inverse and action is not None and self.z1_representation == "ee_state_delta":
            observations = dict(new_transition.get(TransitionKey.OBSERVATION, {}))
            state = observations.get(OBS_STATE)
            if not isinstance(state, torch.Tensor) or not self.ee_state_anchor_indices:
                raise ValueError("ee_state_delta requires height-invariant EE state channels")
            if state.ndim == action.ndim:
                ee_state_anchor = state[
                    ..., self.state_history_length - 1, list(self.ee_state_anchor_indices)
                ]
            elif state.ndim == action.ndim - 1:
                ee_state_anchor = state[..., list(self.ee_state_anchor_indices)]
            else:
                raise ValueError(
                    f"Cannot extract EE anchor from state={tuple(state.shape)}, action={tuple(action.shape)}"
                )
            if self.ee_reference_fallback == "supervision_mount_v1" and self.ee_supervision_source == "recorded_action":
                from lerobot.utils.command_reference import MOUNT_DELTA_KEY, command_space_state
                if len(self.ee_reference_roll_pitch_indices) != 2 or MOUNT_DELTA_KEY not in observations:
                    raise ValueError("Raw-command reference requires recording-keyed mount provenance")
                current = state[..., self.state_history_length - 1, :] if state.ndim == action.ndim else state
                ee_state_anchor = command_space_state(
                    ee_state_anchor, current[..., list(self.ee_reference_roll_pitch_indices)],
                    observations.pop(MOUNT_DELTA_KEY).to(device=state.device, dtype=state.dtype))
                new_transition[TransitionKey.OBSERVATION] = observations
            if self.ee_delta_reference == "previous_command":
                history = observations[OBS_ACTION_HISTORY]
                if len(self.ee_history_anchor_indices) != 9 or history.shape[-2] < 1:
                    raise ValueError("previous_command reference requires EE command history")
                complementary = new_transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {}
                valid = ~complementary[f"{OBS_ACTION_HISTORY}_is_pad"].bool()
                feature_pad = complementary.get(f"{OBS_ACTION_HISTORY}_feature_is_pad")
                if feature_pad is not None:
                    valid = valid & ~feature_pad[..., list(self.ee_history_anchor_indices)].any(dim=-1)
                ee_state_anchor = command_reference_anchor(
                    ee_state_anchor, history[..., list(self.ee_history_anchor_indices)], valid
                )
            if getattr(self, "record_reference_anchor", False):
                # Offline diagnostics only, before normalization/selection.
                complementary = dict(new_transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {})
                complementary["ee_reference_anchor"] = ee_state_anchor
                new_transition[TransitionKey.COMPLEMENTARY_DATA] = complementary
        if not self.inverse and self.state_indices:
            observations = dict(new_transition.get(TransitionKey.OBSERVATION, {}))
            state = observations.get(OBS_STATE)
            if state is not None:
                observations[OBS_STATE] = state[..., list(self.state_indices)]
                new_transition[TransitionKey.OBSERVATION] = observations

        if action is None:
            return new_transition
        if self.inverse:
            transformed = decode_b2_action_chunk(
                action,
                dt=self.dt,
                representation=self.representation,
            )
        else:
            complementary = new_transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {}
            is_pad = complementary.get(f"{ACTION}_is_pad")
            transformed = encode_b2_action_chunk(
                action,
                dt=self.dt,
                is_pad=is_pad,
                ee_state_anchor=ee_state_anchor,
                representation=self.representation,
                z1_representation=self.z1_representation,
                ee_delta_rotation_representation=self.ee_delta_rotation_representation,
                predict_arm_teleop_inactive=self.predict_arm_teleop_inactive,
                predict_arm_reset=self.predict_arm_reset,
                predict_ee_pose=self.predict_ee_pose,
                predict_gripper=self.predict_gripper,
                include_task_complete=self.include_task_complete,
                include_task_blocked=self.include_task_blocked,
                task_blocked=complementary.get(TASK_BLOCKED_KEY),
            )
            if self.z1_representation in {"ee_delta", "ee_state_delta"}:
                complementary = dict(new_transition.get(TransitionKey.COMPLEMENTARY_DATA, {}) or {})
                complementary[EE_DELTA_VALID_KEY] = ee_delta_sample_validity(
                    action,
                    is_pad,
                    representation=self.z1_representation,
                    supervision_mode=self.ee_delta_supervision_mode,
                )
                if is_pad is not None and self.z1_representation == "ee_delta":
                    complementary[f"{ACTION}_is_pad"] = is_pad[..., :-1] | is_pad[..., 1:]
                    if MASK_KEY in complementary:
                        excluded = complementary[MASK_KEY]
                        complementary[MASK_KEY] = excluded[..., :-1] | excluded[..., 1:]
                if self.z1_representation == 'ee_delta':
                    from lerobot.action_supervision import COMPLETION_MASK_KEY
                    if COMPLETION_MASK_KEY in complementary:
                        complementary[COMPLETION_MASK_KEY] = complementary[COMPLETION_MASK_KEY][..., :-1]
                new_transition[TransitionKey.COMPLEMENTARY_DATA] = complementary
        new_transition[TransitionKey.ACTION] = transformed
        return new_transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features

    def get_config(self) -> dict[str, Any]:
        return {
            "dt": self.dt,
            "inverse": self.inverse,
            "include_task_complete": self.include_task_complete,
            "include_task_blocked": self.include_task_blocked,
            "representation": self.representation,
            "z1_representation": self.z1_representation,
            "ee_delta_rotation_representation": self.ee_delta_rotation_representation,
            "ee_delta_supervision_mode": self.ee_delta_supervision_mode,
            "ee_supervision_source": self.ee_supervision_source,
            "ee_delta_reference": self.ee_delta_reference,
            "ee_reference_fallback": self.ee_reference_fallback,
            "ee_reference_roll_pitch_indices": list(self.ee_reference_roll_pitch_indices),
            "ee_history_anchor_indices": list(self.ee_history_anchor_indices),
            "ee_state_anchor_indices": list(self.ee_state_anchor_indices),
            "predict_arm_teleop_inactive": self.predict_arm_teleop_inactive,
            "predict_arm_reset": self.predict_arm_reset,
            "predict_ee_pose": self.predict_ee_pose,
            "predict_gripper": self.predict_gripper,
            "state_indices": list(self.state_indices),
            "state_history_length": self.state_history_length,
            "keep_state_history": self.keep_state_history,
            "supervise_terminal_static_padding": self.supervise_terminal_static_padding,
        }


def reconcile_pi05_action_representation_processors(
    config: PI05Config,
    preprocessor: PolicyProcessorPipeline,
    postprocessor: PolicyProcessorPipeline,
    dataset_stats: dict[str, dict[str, Any]] | None,
    transformed_action_stats: dict[str, Any] | None = None,
) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """Insert or refresh PI0.5 action-representation steps during fine-tuning."""
    if not config.io_schema_resolved:
        return preprocessor, postprocessor
    if config.action_dt_seconds is None:
        raise ValueError("action_dt_seconds must be resolved from the model control frequency")

    # Saved prompt formatting is independent of continuous state memory. Old
    # checkpoints can use both; loading/resuming must not rewrite their prompt.
    raw_dataset_stats = dataset_stats
    transformed_stats = make_pi05_action_stats(
        dataset_stats,
        transformed_action_stats=transformed_action_stats,
        dt=config.action_dt_seconds,
        chunk_size=config.chunk_size,
        state_indices=tuple(config.state_feature_indices or ()),
        **action_schema_kwargs(config),
    )
    if transformed_stats is not None:
        preprocessor = hotswap_stats(preprocessor, transformed_stats)
        postprocessor = hotswap_stats(postprocessor, transformed_stats)

    desired_pre_step = Pi05ActionRepresentationProcessorStep(
        **_ee_reference_kwargs(config),
        dt=config.action_dt_seconds,
        state_indices=tuple(config.state_feature_indices or ()),
        state_history_length=(config.state_num_frames if config.state_action_encoding == "continuous" else 1),
        keep_state_history=config.state_action_encoding == "continuous",
        representation=config.b2_action_representation,
        z1_representation=config.z1_action_representation,
        ee_delta_rotation_representation=config.ee_delta_rotation_representation,
        ee_delta_supervision_mode=config.ee_delta_supervision_mode,
        ee_supervision_source=config.ee_supervision_source,
        ee_state_anchor_indices=tuple(config.ee_state_anchor_indices or ()),
        predict_arm_teleop_inactive=config.action_predict_arm_teleop_inactive,
        predict_arm_reset=config.action_predict_arm_reset,
        predict_ee_pose=config.action_predict_ee_pose,
        predict_gripper=config.action_predict_gripper,
        include_task_complete=config.action_predict_task_complete,
        include_task_blocked=config.action_predict_task_blocked,
        supervise_terminal_static_padding=config.action_supervise_terminal_static_padding,
    )
    steps = [
        desired_pre_step if isinstance(step, Pi05ActionRepresentationProcessorStep) else step
        for step in preprocessor.steps
    ]
    if not any(isinstance(step, Pi05ActionRepresentationProcessorStep) for step in steps):
        normalizer_index = next(
            i for i, step in enumerate(steps) if isinstance(step, NormalizerProcessorStep)
        )
        steps.insert(normalizer_index, desired_pre_step)

    saved_history_normalizer = next((
        step for step in steps if _is_history_normalizer(step)
    ), None)
    history_quantile_fallback = (
        saved_history_normalizer.quantile_fallback_to_min_max
        if saved_history_normalizer is not None else False
    )
    history_steps = _action_history_steps(config, raw_dataset_stats)
    steps = [
        step
        for step in steps
        if not isinstance(step, Pi05SplitActionHistoryProcessorStep)
        and not (
            _is_history_normalizer(step)
        )
    ]
    if history_steps:
        split_step, history_normalizer = history_steps
        relative_index = next(
            i for i, step in enumerate(steps) if isinstance(step, RelativeActionsProcessorStep)
        )
        steps.insert(relative_index, split_step)
        if history_normalizer is not None:
            if (raw_dataset_stats is None or reference_only(config)) and saved_history_normalizer is not None:
                # Deployment/ordinary resume have no raw dataset statistics:
                # keep the loaded tensor statistics instead of replacing them
                # by an empty normalizer. Refresh only for explicit new data.
                history_normalizer.load_state_dict(saved_history_normalizer.state_dict())
            # Refreshing stats must preserve the checkpoint's normalization convention.
            history_normalizer.quantile_fallback_to_min_max = history_quantile_fallback
            main_normalizer_index = next(
                i for i, step in enumerate(steps) if isinstance(step, NormalizerProcessorStep)
            )
            steps.insert(main_normalizer_index + 1, history_normalizer)
    preprocessor.steps = steps

    desired_post_step = Pi05ActionRepresentationProcessorStep(
        dt=config.action_dt_seconds,
        inverse=True,
        representation=config.b2_action_representation,
        z1_representation=config.z1_action_representation,
        ee_delta_rotation_representation=config.ee_delta_rotation_representation,
        predict_arm_teleop_inactive=config.action_predict_arm_teleop_inactive,
        include_task_complete=config.action_predict_task_complete,
        include_task_blocked=config.action_predict_task_blocked,
    )
    steps = [
        desired_post_step if isinstance(step, Pi05ActionRepresentationProcessorStep) else step
        for step in postprocessor.steps
    ]
    if not any(isinstance(step, Pi05ActionRepresentationProcessorStep) for step in steps):
        unnormalizer_index = next(
            i for i, step in enumerate(steps) if isinstance(step, UnnormalizerProcessorStep)
        )
        steps.insert(unnormalizer_index + 1, desired_post_step)
    postprocessor.steps = steps
    return preprocessor, postprocessor


@ProcessorStepRegistry.register(name="pi05_prepare_state_tokenizer_processor_step")
@dataclass
class Pi05PrepareStateTokenizerProcessorStep(ProcessorStep):
    """
    Processor step to prepare the state and tokenize the language input.
    """

    max_state_dim: int = 32
    task_key: str = "task"
    continuous_state_memory: bool = False

    def get_config(self) -> dict[str, Any]:
        return {
            "max_state_dim": self.max_state_dim,
            "task_key": self.task_key,
            "continuous_state_memory": self.continuous_state_memory,
        }

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()

        state = transition.get(TransitionKey.OBSERVATION, {}).get(OBS_STATE)
        if state is None:
            raise ValueError("State is required for PI05")
        tasks = transition.get(TransitionKey.COMPLEMENTARY_DATA, {}).get(self.task_key)
        if tasks is None:
            raise ValueError("No task found in complementary data")

        full_prompts = []
        for i, task in enumerate(tasks):
            cleaned_text = task.strip().replace("_", " ").replace("\n", " ")
            if self.continuous_state_memory:
                full_prompt = f"Task: {cleaned_text};\nAction: "
            else:
                # TODO: check if this necessary
                state_i = deepcopy(state[i])
                if state_i.ndim > 1:
                    # Non-MEM training expects a single state in the text prompt.
                    # If a caller manually supplies a state window, keep the current state.
                    state_i = state_i[-1]

                # State should already be normalized to [-1, 1] by the NormalizerProcessorStep that runs before this step
                # Discretize into 256 bins (see openpi `PaligemmaTokenizer.tokenize()`)
                state_np = state_i.cpu().numpy()
                discretized_state = np.digitize(state_np, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
                state_str = " ".join(map(str, discretized_state))
                full_prompt = f"Task: {cleaned_text}, State: {state_str};\nAction: "
            full_prompts.append(full_prompt)

        transition[TransitionKey.COMPLEMENTARY_DATA][self.task_key] = full_prompts
        # Normalize state to [-1, 1] range if needed (assuming it's already normalized by normalizer processor step!!)
        # Discretize into 256 bins (see openpi `PaligemmaTokenizer.tokenize()`)
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        This step does not alter the feature definitions.
        """
        return features


def make_pi05_pre_post_processors(
    config: PI05Config,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    transformed_action_stats: dict[str, Any] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """
    Constructs pre-processor and post-processor pipelines for the PI0 policy.

    The pre-processing pipeline prepares input data for the model by:
    1. Renaming features to match pretrained configurations.
    2. Normalizing input and output features based on dataset statistics.
    3. Adding a batch dimension.
    4. Appending a newline character to the task description for tokenizer compatibility.
    5. Tokenizing the text prompt using the PaliGemma tokenizer.
    6. Moving all data to the specified device.

    The post-processing pipeline handles the model's output by:
    1. Moving data to the CPU.
    2. Unnormalizing the output features to their original scale.

    Args:
        config: The configuration object for the PI0 policy.
        dataset_stats: A dictionary of statistics for normalization.
        preprocessor_kwargs: Additional arguments for the pre-processor pipeline.
        postprocessor_kwargs: Additional arguments for the post-processor pipeline.

    Returns:
        A tuple containing the configured pre-processor and post-processor pipelines.
    """

    raw_dataset_stats = dataset_stats
    if config.io_schema_resolved:
        if config.action_dt_seconds is None:
            raise ValueError("action_dt_seconds must be resolved from the model control frequency")
        dataset_stats = make_pi05_action_stats(
            dataset_stats,
            transformed_action_stats=transformed_action_stats,
            dt=config.action_dt_seconds,
            chunk_size=config.chunk_size,
            state_indices=tuple(config.state_feature_indices or ()),
            **action_schema_kwargs(config),
        )

    relative_step = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=config.relative_exclude_joints,
        action_names=config.action_feature_names,
    )

    # OpenPI order: raw → relative → normalize → model → unnormalize → absolute
    input_steps: list[ProcessorStep] = [
        RenameObservationsProcessorStep(rename_map={}),  # To mimic the same processor as pretrained one
        AddBatchDimensionProcessorStep(),
        relative_step,
        # NOTE: NormalizerProcessorStep MUST come before Pi05PrepareStateTokenizerProcessorStep
        # because the tokenizer step expects normalized state in [-1, 1] range for discretization
        NormalizerProcessorStep(
            features={**config.input_features, **config.output_features},
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
        ),
        Pi05PrepareStateTokenizerProcessorStep(
            max_state_dim=config.max_state_dim,
            continuous_state_memory=config.state_action_encoding == "continuous",
        ),
        TokenizerProcessorStep(
            tokenizer_name="google/paligemma-3b-pt-224",
            max_length=config.tokenizer_max_length,
            padding_side="right",
            padding="max_length",
        ),
        DeviceProcessorStep(device=config.device),
    ]

    if config.io_schema_resolved:
        normalizer_index = next(
            i for i, step in enumerate(input_steps) if isinstance(step, NormalizerProcessorStep)
        )
        input_steps.insert(
            normalizer_index,
            Pi05ActionRepresentationProcessorStep(
                **_ee_reference_kwargs(config),
                dt=config.action_dt_seconds,
                state_indices=tuple(config.state_feature_indices or ()),
                state_history_length=(
                    config.state_num_frames if config.state_action_encoding == "continuous" else 1
                ),
                keep_state_history=config.state_action_encoding == "continuous",
                representation=config.b2_action_representation,
                z1_representation=config.z1_action_representation,
                ee_delta_rotation_representation=config.ee_delta_rotation_representation,
                ee_delta_supervision_mode=config.ee_delta_supervision_mode,
                ee_supervision_source=config.ee_supervision_source,
                ee_state_anchor_indices=tuple(config.ee_state_anchor_indices or ()),
                predict_arm_teleop_inactive=config.action_predict_arm_teleop_inactive,
                predict_arm_reset=config.action_predict_arm_reset,
                predict_ee_pose=config.action_predict_ee_pose,
                predict_gripper=config.action_predict_gripper,
                include_task_complete=config.action_predict_task_complete,
                include_task_blocked=config.action_predict_task_blocked,
                supervise_terminal_static_padding=config.action_supervise_terminal_static_padding,
            ),
        )

    history_steps = _action_history_steps(config, raw_dataset_stats)
    if history_steps:
        split_step, history_normalizer = history_steps
        relative_index = next(
            i for i, step in enumerate(input_steps) if isinstance(step, RelativeActionsProcessorStep)
        )
        input_steps.insert(relative_index, split_step)
        main_normalizer_index = next(
            i
            for i, step in enumerate(input_steps)
            if isinstance(step, NormalizerProcessorStep)
            and not _is_history_normalizer(step)
        )
        if history_normalizer is not None:
            input_steps.insert(main_normalizer_index + 1, history_normalizer)

    output_steps: list[ProcessorStep] = [
        UnnormalizerProcessorStep(
            features=config.output_features, norm_map=config.normalization_mapping, stats=dataset_stats
        ),
        AbsoluteActionsProcessorStep(enabled=config.use_relative_actions, relative_step=relative_step),
        DeviceProcessorStep(device="cpu"),
    ]
    if config.io_schema_resolved:
        output_steps.insert(
            1,
            Pi05ActionRepresentationProcessorStep(
                dt=config.action_dt_seconds,
                inverse=True,
                representation=config.b2_action_representation,
                z1_representation=config.z1_action_representation,
                ee_delta_rotation_representation=config.ee_delta_rotation_representation,
                predict_arm_teleop_inactive=config.action_predict_arm_teleop_inactive,
                include_task_complete=config.action_predict_task_complete,
                include_task_blocked=config.action_predict_task_blocked,
            ),
        )

    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=input_steps,
            name=POLICY_PREPROCESSOR_DEFAULT_NAME,
        ),
        PolicyProcessorPipeline[PolicyAction, PolicyAction](
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )

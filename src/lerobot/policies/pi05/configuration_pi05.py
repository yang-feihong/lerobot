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

import json
import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import (
    AdamWConfig,
    ConstantWithWarmupSchedulerConfig,
    CosineDecayWithWarmupSchedulerConfig,
)
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from lerobot.utils.reset_presets import default_reset_presets, validate_reset_presets

from ..rtc.configuration_rtc import RTCConfig, TrainingRTCConfig

DEFAULT_IMAGE_SIZE = 224
PI05_DEPLOYMENT_METADATA_NAME = "pi05_deployment_metadata.json"


@PreTrainedConfig.register_subclass("pi05")
@dataclass
class PI05Config(PreTrainedConfig):
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    dtype: str = "float32"  # Options: "bfloat16", "float32"

    n_obs_steps: int = 1
    chunk_size: int = 50  # Number of action steps to predict, in openpi called "action_horizon"
    n_action_steps: int = 50  # Number of action steps to execute

    # Shorter state and action vectors will be padded to these dimensions
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Flow matching parameters: see openpi `PI0Pytorch`
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    # Relative actions: converts absolute actions to relative (relative to state).
    use_relative_actions: bool = False
    # Joint names to exclude from relative (kept absolute). Empty list = all dims relative.
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    # Populated at runtime from dataset metadata by make_policy.
    action_feature_names: list[str] | None = None
    dataset_action_feature_names: list[str] | None = None
    dataset_state_feature_names: list[str] | None = None
    resolved_state_feature_names: list[str] | None = None
    state_feature_indices: list[int] | None = None
    io_schema_resolved: bool = False
    # Dataset/runtime timing and camera contract resolved by make_policy.
    control_frequency_hz: float | None = None
    # Training provenance used for timestamp resampling and resume checks. This
    # is intentionally excluded from pi05_deployment_metadata.json.
    dataset_frequency_hz: float | None = None
    # Explicit model camera/token order; historical name kept for compatibility.
    # This must not be copied from the dataset's JSON insertion order.
    dataset_camera_keys: list[str] | None = None

    # Robot I/O schema. These selections are serialized in every checkpoint.
    # The defaults retain only arm q, gripper feedback, and B2 trunk pose/height.
    state_use_arm_joint_positions: bool = True
    state_use_arm_joint_velocities: bool = False
    state_use_arm_gripper_feedback: bool = True
    state_use_b2_joint_positions: bool = False
    state_use_b2_joint_velocities: bool = False
    state_use_b2_trunk_pose: bool = True
    state_use_b2_linear_velocity: bool = False
    state_use_b2_angular_velocity: bool = False
    b2_action_representation: str = "velocity"  # "velocity" or "pose_delta"
    z1_action_representation: str = "ee_delta"  # "ee_delta" or "ee_state_delta"
    # Fixed-anchor ee_state_delta only: use the last model-visible history command.
    ee_delta_reference: str = "current_state"  # or "previous_command"
    # Old checkpoints omit this field. Fresh formal training opts into v1.
    ee_reference_fallback: str = "physical_state_v0"
    # Missing in historical configs: retain their full temporal command inputs.
    # Fresh formal runs explicitly select ee_reference_only_v1 instead.
    ee_reference_input_mode: str = "legacy_history"
    # None preserves historical checkpoint loading. Fresh training resolves it to physical.
    model_ee_frame: str | None = None
    ee_delta_rotation_representation: str = "rot6d"  # "rot6d" or "rotvec"
    action_predict_arm_teleop_inactive: bool = True
    action_predict_arm_reset: bool = True
    # False is the explicit legacy checkpoint contract: reset -> middle.
    action_predict_reset_preset: bool = False
    reset_preset_catalog: list[dict] = field(default_factory=default_reset_presets)
    reset_preset_loss_weight: float = 1.0
    reset_preset_manifest_sha256: str | None = None
    action_predict_ee_pose: bool = True
    action_predict_gripper: bool = True
    action_predict_task_complete: bool = True
    # Instruction-relative "cannot execute from the current state" signal.
    # Together with task_complete this encodes active=(0,0), complete=(1,0),
    # blocked=(0,1). It is intentionally trained by the normal flow objective.
    action_predict_task_blocked: bool = False
    semantic_view_manifest_sha256: str | None = None
    semantic_view_manifest_version: int | None = None
    semantic_state_instruction_matrix: dict[str, dict[str, dict[str, str]]] = field(default_factory=dict)
    semantic_view_kind_weights: dict[str, float] = field(default_factory=dict)
    discrete_action_training_mode: str = "continuous_flow"
    ee_target_dataset_semantics: str = "joint_control_inactive_interpolated"
    # Shared by future supervision and historical command inputs.
    # recorded_action selects stored action[5:14], not necessarily raw VR.
    ee_supervision_source: str = "control_action"
    ee_state_anchor_indices: list[int] | None = None
    ee_delta_supervision_mode: str = "all"
    gripper_target_representation: str = "continuous_position"
    # A legal terminal hold is continued through the right-padded portion of
    # the action horizon and remains supervised. Non-static endings and
    # observation/history padding remain masked.
    action_supervise_terminal_static_padding: bool = True

    # Real-Time Chunking (RTC) configuration
    rtc_config: RTCConfig | None = None
    # Training objective is independent of the deployment RTC mode.
    training_rtc_config: TrainingRTCConfig | None = None

    image_resolution: tuple[int, int] = (
        DEFAULT_IMAGE_SIZE,
        DEFAULT_IMAGE_SIZE,
    )  # see openpi `preprocessing_pytorch.py`

    # Add empty images. Used to add empty cameras when no image features are present.
    empty_cameras: int = 0

    # Training only: per-time probability of replacing one valid camera by noise.
    image_frame_mask_probability: float = 0.0

    tokenizer_max_length: int = 200  # see openpi `__post_init__`

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for state
            "ACTION": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for action
        }
    )

    # Training settings
    gradient_checkpointing: bool = False  # Enable gradient checkpointing for memory optimization
    compile_model: bool = False  # Whether to use torch.compile for model optimization
    compile_mode: str = "max-autotune"  # Torch compile mode
    device: str | None = None  # Device to use for the model (None = auto-detect)

    # Finetuning settings
    freeze_vision_encoder: bool = False  # Freeze only the vision encoder
    train_expert_only: bool = False  # Freeze entire VLM, train only action expert and projections
    # Old optimizer checkpoints included PEFT's unused original copies. Opt in
    # for new runs so restoring old optimizer parameter groups remains possible.
    peft_train_active_modules_only: bool = False
    # State/action memory projections and structured action heads do not exist in the
    # base PI0.5 checkpoint. Train these randomly initialized modules faster than the
    # pretrained backbone and action expert.
    new_module_optimizer_lr_multiplier: float = 40.0

    # B2+Z1 VLA gate-aware action loss.
    #
    # The raw dataset is 16D. The default switches above keep a 16D model
    # schema; disabling optional groups updates names and indices at
    # runtime while keeping the same flow-matching head:
    #
    #   [0:3]    B2 local x, y, yaw     continuous, always supervised
    #   [3]      arm_teleop_inactive    bool/gate, class-balanced
    #   [4]      arm_reset              bool/gate, class-balanced
    #   EE        absolute rot6d+xyz, or delta rotvec+xyz for new EE-delta training;
    #             continuous and supervised only when both transition endpoints are active/non-reset
    #   gripper   physical two-state target, trained by a class-balanced discrete head
    #   complete  explicit absorbing completion state
    #            Current B2+Z1 data stores gripper as two raw values (0 and a negative
    #            target position), so its active/event class lives on the negative side
    #            after quantile normalization. Override action_gripper_target_true_side
    #            if a future dataset stores gripper differently.
    #
    # "group_balanced" is the historical v1 behavior: it independently
    # normalizes continuous and discrete targets and adds both group means.
    # "group_balanced_v2" uses an explicitly weighted, normalized mean of the
    # two group losses. This keeps the total scale stable and makes the group
    # weights effective. The default 3:1 ratio gives continuous motion 75% and
    # all discrete controls together 25% of the action objective.
    # "auto" and "always" retain the historical shared-denominator behavior
    # so saved training configurations remain reproducible.
    action_loss_schema: str = "group_balanced_v2"
    action_bool_loss_weight: float = 4.0
    action_continuous_loss_weight: float = 1.0
    action_continuous_group_weight: float = 3.0
    action_discrete_group_weight: float = 1.0
    action_masked_continuous_min_weight: float = 0.0
    action_bool_balance_eps: float = 1e-3
    structured_action_crf_initial_stay_bias: float = 4.0
    # Resolved once from the complete train split before policy construction.
    # Every enabled bool uses the same fixed prior on every rank/microbatch.
    action_bool_true_fractions: dict[str, float] = field(default_factory=dict)
    action_gripper_target_true_side: str = "negative"  # "negative" or "positive"
    action_gripper_negative_value: float = -1.0471976
    action_gripper_nonnegative_value: float = 0.0
    # Keep a bounded number of chunk starts whose current input is already in
    # the explicit completion tail. This teaches stable stopping without letting
    # arbitrarily long post-task bag tails dominate training and validation.
    task_complete_sample_tail_seconds: float | None = 2.0

    # Persisted as 1 / model control frequency for SE(2) encode/decode.
    action_dt_seconds: float | None = None
    # Retained only so retired checkpoints fail with an explicit diagnostic.
    b2_global_pose_state_indices: list[int] | None = None

    # MEM-ViT settings. Passing mem_vit_checkpoint also enables MEM-ViT.
    mem_vit_enabled: bool = False
    mem_vit_checkpoint: str | None = None
    # Portable identities for immutable base artifacts. Filesystem paths are
    # runtime locations only; checkpoints bind to these ids and content hashes.
    policy_base_artifact_id: str | None = None
    policy_base_sha256: str | None = None
    mem_vit_artifact_id: str | None = None
    mem_vit_sha256: str | None = None
    policy_tokenizer_artifact_id: str | None = None
    policy_tokenizer_sha256: str | None = None
    # Set when a PEFT checkpoint contains the complete MEM-ViT base tensors.
    # Historical checkpoints leave this false and need the distillation asset.
    mem_vit_base_weights_embedded: bool = False
    mem_vit_embedded_tensor_count: int = 0
    # Preserve historical checkpoints' full MEM-ViT tuning unless explicitly changed.
    # freeze_vision_encoder takes precedence over this setting.
    mem_vit_finetune_mode: str = "full"  # "full", "lora", or "frozen"
    mem_vit_num_frames: int = 6
    mem_vit_min_num_frames: int | None = None
    mem_vit_max_num_frames: int | None = None
    mem_vit_frame_stride: int = 1
    # Physical history interval. When set, the loader resolves frame_stride
    # against each dataset's native FPS instead of treating rows as time.
    mem_vit_frame_interval_seconds: float | None = 0.5
    # Training-only hierarchical history timing augmentation. A sample-level
    # base interval models systematic speed bias; per-gap jitter models local
    # timing variation. Deployment keeps the nominal interval above.
    mem_vit_random_interval_sampling: bool = False
    mem_vit_global_interval_std_seconds: float = 0.15
    mem_vit_local_interval_std_seconds: float = 0.05
    mem_vit_min_interval_seconds: float = 0.25
    mem_vit_max_interval_seconds: float = 1.0
    mem_vit_temporal_every: int = 4
    mem_vit_use_original_for_k1: bool = True
    state_action_encoding: str = "text"
    # Maximum continuous state history. Training samples a visible suffix of
    # 1..available frames per example; evaluation/inference keep all available.
    state_num_frames: int = 13
    state_history_frame_stride: int = 1
    state_history_frame_interval_seconds: float = 0.04
    # Opt-in for compatibility with saved models; fresh shell training enables it.
    state_history_augmentation: bool = False
    action_history_enabled: bool = False
    # Training-only ideal pause, measured in state-history intervals; zero is a no-op.
    history_pause_max_steps: int = 0
    # Executed input commands, not selected output/loss channels. Default: base
    # velocity (3), arm mode (2), control EE (9), gripper (1), reset target q (6).
    # None selects this default schema; explicit saved lists retain their meaning.
    action_history_feature_names: list[str] | None = None
    # None resolves new/reset-target schemas to v2, explicit old lists to legacy.
    action_history_ee_semantics: str | None = None
    max_action_history_dim: int = 32

    # Optimizer settings: see openpi `AdamW`
    optimizer_lr: float = 2.5e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    lr_scheduler_type: str = "constant_with_warmup"
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    tokenizer_max_length: int = 200  # see openpi `__post_init__`

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.image_frame_mask_probability) or not (
            0 <= self.image_frame_mask_probability <= 1
        ):
            raise ValueError("image_frame_mask_probability must be finite and in [0, 1]")
        validate_reset_presets(self.reset_preset_catalog)
        if not math.isfinite(self.reset_preset_loss_weight) or self.reset_preset_loss_weight <= 0:
            raise ValueError("reset_preset_loss_weight must be positive")
        if self.action_predict_reset_preset and not self.action_predict_arm_reset:
            raise ValueError("Reset preset selection requires the reset gate")

        # Validate configuration
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )

        if self.training_rtc_config is not None and self.training_rtc_config.enabled:
            if self.training_rtc_config.simulated_delay > self.chunk_size:
                raise ValueError("training RTC simulated_delay must not exceed chunk_size")
            if self.discrete_action_training_mode != "continuous_flow":
                raise ValueError("training RTC requires discrete_action_training_mode='continuous_flow'")
        if (
            self.rtc_config is not None
            and self.rtc_config.enabled
            and self.rtc_config.mode == "training"
            and not (self.training_rtc_config is not None and self.training_rtc_config.enabled)
        ):
            raise ValueError("RTC mode='training' requires an enabled training_rtc_config checkpoint")

        if self.paligemma_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid paligemma_variant: {self.paligemma_variant}")

        if self.action_expert_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid action_expert_variant: {self.action_expert_variant}")

        if self.dtype not in ["bfloat16", "float32"]:
            raise ValueError(f"Invalid dtype: {self.dtype}")
        if self.lr_scheduler_type not in ["constant_with_warmup", "cosine_decay_with_warmup"]:
            raise ValueError(
                "lr_scheduler_type must be constant_with_warmup or cosine_decay_with_warmup, "
                f"got {self.lr_scheduler_type}"
            )
        if self.action_loss_schema not in [
            "auto",
            "always",
            "group_balanced",
            "group_balanced_v2",
            "off",
            "uniform_valid",
        ]:
            raise ValueError(
                "Invalid action_loss_schema: "
                f"{self.action_loss_schema}. Expected 'auto', 'always', 'group_balanced', "
                "'group_balanced_v2', 'off', or 'uniform_valid'."
            )
        if self.discrete_action_training_mode not in ["continuous_flow", "structured_temporal"]:
            raise ValueError(
                "discrete_action_training_mode must be 'continuous_flow' or "
                f"'structured_temporal', got {self.discrete_action_training_mode!r}"
            )
        if self.action_predict_task_blocked and self.discrete_action_training_mode != "continuous_flow":
            raise ValueError("task_blocked is a flow-matching output and requires continuous_flow")
        if self.action_predict_arm_teleop_inactive != self.action_predict_arm_reset:
            raise ValueError(
                "arm_teleop_inactive and arm_reset jointly encode the mutually exclusive "
                "TELEOP/INACTIVE/RESET arm mode and must be enabled or disabled together"
            )
        if self.discrete_action_training_mode == "structured_temporal" and not all(
            (
                self.action_predict_arm_teleop_inactive,
                self.action_predict_arm_reset,
                self.action_predict_gripper,
                self.action_predict_task_complete,
            )
        ):
            raise ValueError(
                "structured_temporal requires arm_teleop_inactive, arm_reset, gripper, and "
                "task_complete outputs"
            )
        if self.b2_action_representation not in ["velocity", "pose_delta"]:
            raise ValueError(
                "b2_action_representation must be 'velocity' or 'pose_delta', got "
                f"{self.b2_action_representation!r}"
            )
        if self.z1_action_representation not in ["ee_delta", "ee_state_delta"]:
            raise ValueError(
                "z1_action_representation must be 'ee_delta' or 'ee_state_delta', got "
                f"{self.z1_action_representation!r}"
            )
        if self.ee_delta_rotation_representation not in ["rot6d", "rotvec"]:
            raise ValueError(
                "ee_delta_rotation_representation must be 'rot6d' or 'rotvec', got "
                f"{self.ee_delta_rotation_representation!r}"
            )
        if self.ee_target_dataset_semantics != "joint_control_inactive_interpolated":
            raise ValueError(
                "ee_target_dataset_semantics must be 'joint_control_inactive_interpolated', got "
                f"{self.ee_target_dataset_semantics!r}"
            )
        if self.ee_supervision_source not in {"control_action", "recorded_action"}:
            raise ValueError(f"Unsupported ee_supervision_source: {self.ee_supervision_source!r}")
        if self.ee_delta_supervision_mode not in {"active_only", "all"}:
            raise ValueError(
                "ee_delta_supervision_mode must be 'active_only' or 'all', got "
                f"{self.ee_delta_supervision_mode!r}"
            )
        if self.gripper_target_representation not in {"binary_position", "continuous_position"}:
            raise ValueError(
                "gripper_target_representation must be 'binary_position' or 'continuous_position', got "
                f"{self.gripper_target_representation!r}"
            )
        if (
            self.discrete_action_training_mode == "structured_temporal"
            and self.gripper_target_representation != "binary_position"
        ):
            raise ValueError("structured_temporal requires gripper_target_representation='binary_position'")
        if (
            self.action_loss_schema == "uniform_valid"
            and self.discrete_action_training_mode != "continuous_flow"
        ):
            raise ValueError(
                "uniform_valid action loss requires discrete_action_training_mode='continuous_flow'"
            )
        if not any(self.state_feature_switches().values()):
            raise ValueError("At least one state_use_* switch must be true")
        if self.action_bool_loss_weight <= 0:
            raise ValueError(f"action_bool_loss_weight must be > 0, got {self.action_bool_loss_weight}")
        if self.new_module_optimizer_lr_multiplier <= 0:
            raise ValueError(
                "new_module_optimizer_lr_multiplier must be > 0, got "
                f"{self.new_module_optimizer_lr_multiplier}"
            )
        if self.structured_action_crf_initial_stay_bias < 0:
            raise ValueError(
                "structured_action_crf_initial_stay_bias must be >= 0, got "
                f"{self.structured_action_crf_initial_stay_bias}"
            )
        if self.task_complete_sample_tail_seconds is not None and self.task_complete_sample_tail_seconds < 0:
            raise ValueError("task_complete_sample_tail_seconds must be >= 0 or None")
        invalid_bool_fractions = {
            name: fraction
            for name, fraction in self.action_bool_true_fractions.items()
            if not 0.0 <= fraction <= 1.0
        }
        if invalid_bool_fractions:
            raise ValueError(
                f"action_bool_true_fractions must be between 0 and 1 inclusive, got {invalid_bool_fractions}"
            )
        if self.action_continuous_loss_weight <= 0:
            raise ValueError(
                f"action_continuous_loss_weight must be > 0, got {self.action_continuous_loss_weight}"
            )
        if self.action_continuous_group_weight <= 0:
            raise ValueError(
                f"action_continuous_group_weight must be > 0, got {self.action_continuous_group_weight}"
            )
        if self.action_discrete_group_weight <= 0:
            raise ValueError(
                f"action_discrete_group_weight must be > 0, got {self.action_discrete_group_weight}"
            )
        if self.action_masked_continuous_min_weight < 0:
            raise ValueError(
                "action_masked_continuous_min_weight must be >= 0, got "
                f"{self.action_masked_continuous_min_weight}"
            )
        if self.action_gripper_target_true_side not in ["negative", "positive"]:
            raise ValueError(
                "Invalid action_gripper_target_true_side: "
                f"{self.action_gripper_target_true_side}. Expected 'negative' or 'positive'."
            )
        if self.action_dt_seconds is not None and self.action_dt_seconds <= 0:
            raise ValueError(f"action_dt_seconds must be positive, got {self.action_dt_seconds}")
        if self.control_frequency_hz is not None and self.control_frequency_hz <= 0:
            raise ValueError(f"control_frequency_hz must be positive, got {self.control_frequency_hz}")
        if self.dataset_frequency_hz is not None and self.dataset_frequency_hz <= 0:
            raise ValueError(f"dataset_frequency_hz must be positive, got {self.dataset_frequency_hz}")
        if self.mem_vit_checkpoint is not None:
            self.mem_vit_enabled = True
        for name in ("policy_base_sha256", "mem_vit_sha256", "policy_tokenizer_sha256"):
            digest = getattr(self, name)
            if digest is not None and (
                len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)
            ):
                raise ValueError(f"{name} must be a lowercase 64-character SHA256 digest")
        if (self.policy_base_artifact_id is None) != (self.policy_base_sha256 is None):
            raise ValueError("policy base artifact id and SHA256 must be configured together")
        if (self.mem_vit_artifact_id is None) != (self.mem_vit_sha256 is None):
            raise ValueError("MEM-ViT artifact id and SHA256 must be configured together")
        if (self.policy_tokenizer_artifact_id is None) != (self.policy_tokenizer_sha256 is None):
            raise ValueError("policy tokenizer artifact id and SHA256 must be configured together")
        if self.mem_vit_artifact_id is not None and not self.mem_vit_enabled:
            raise ValueError("MEM-ViT artifact identity requires mem_vit_enabled=true")
        if self.mem_vit_embedded_tensor_count < 0:
            raise ValueError("mem_vit_embedded_tensor_count must be non-negative")
        if self.mem_vit_base_weights_embedded != (self.mem_vit_embedded_tensor_count > 0):
            raise ValueError("mem_vit_base_weights_embedded and mem_vit_embedded_tensor_count disagree")
        if self.mem_vit_base_weights_embedded and not self.mem_vit_enabled:
            raise ValueError("embedded MEM-ViT weights require mem_vit_enabled=true")
        if self.mem_vit_finetune_mode not in {"full", "lora", "frozen"}:
            raise ValueError("mem_vit_finetune_mode must be 'full', 'lora', or 'frozen'")
        if self.mem_vit_enabled and self.mem_vit_frame_interval_seconds is None:
            raise ValueError("MEM deployment requires mem_vit_frame_interval_seconds")
        if self.mem_vit_num_frames < 1:
            raise ValueError(f"mem_vit_num_frames must be >= 1, got {self.mem_vit_num_frames}")
        if (self.mem_vit_min_num_frames is None) != (self.mem_vit_max_num_frames is None):
            raise ValueError("mem_vit_min_num_frames and mem_vit_max_num_frames must be set together")
        if self.mem_vit_min_num_frames is not None and self.mem_vit_max_num_frames is not None:
            if self.mem_vit_min_num_frames < 1:
                raise ValueError(f"mem_vit_min_num_frames must be >= 1, got {self.mem_vit_min_num_frames}")
            if self.mem_vit_max_num_frames < self.mem_vit_min_num_frames:
                raise ValueError(
                    "mem_vit_max_num_frames must be >= mem_vit_min_num_frames, got "
                    f"{self.mem_vit_max_num_frames} < {self.mem_vit_min_num_frames}"
                )
            self.mem_vit_num_frames = self.mem_vit_max_num_frames
        if self.mem_vit_frame_stride < 1:
            raise ValueError(f"mem_vit_frame_stride must be >= 1, got {self.mem_vit_frame_stride}")
        if self.mem_vit_frame_interval_seconds is not None and self.mem_vit_frame_interval_seconds <= 0:
            raise ValueError(
                f"mem_vit_frame_interval_seconds must be positive, got {self.mem_vit_frame_interval_seconds}"
            )
        if self.mem_vit_random_interval_sampling:
            if not self.mem_vit_enabled:
                raise ValueError("Random MEM history intervals require mem_vit_enabled=true")
            if self.mem_vit_frame_interval_seconds is None:
                raise ValueError("Random MEM history intervals require a nominal frame interval")
            if self.mem_vit_global_interval_std_seconds < 0:
                raise ValueError("mem_vit_global_interval_std_seconds must be non-negative")
            if self.mem_vit_local_interval_std_seconds < 0:
                raise ValueError("mem_vit_local_interval_std_seconds must be non-negative")
            if self.mem_vit_min_interval_seconds <= 0:
                raise ValueError("mem_vit_min_interval_seconds must be positive")
            if self.mem_vit_max_interval_seconds < self.mem_vit_min_interval_seconds:
                raise ValueError("mem_vit_max_interval_seconds must be >= mem_vit_min_interval_seconds")
            if not (
                self.mem_vit_min_interval_seconds
                <= self.mem_vit_frame_interval_seconds
                <= self.mem_vit_max_interval_seconds
            ):
                raise ValueError("mem_vit_frame_interval_seconds must lie within the random interval bounds")
        if self.mem_vit_temporal_every < 1:
            raise ValueError(f"mem_vit_temporal_every must be >= 1, got {self.mem_vit_temporal_every}")
        if self.state_action_encoding not in {"text", "continuous"}:
            raise ValueError(
                f"state_action_encoding must be 'text' or 'continuous', got {self.state_action_encoding!r}"
            )
        if self.state_history_augmentation and self.state_action_encoding != "continuous":
            raise ValueError("state_history_augmentation requires continuous state encoding")
        if self.state_history_augmentation and self.history_pause_max_steps > 0:
            raise ValueError("Random history timing cannot be combined with fixed-clock pause augmentation")
        if self.state_num_frames < 1:
            raise ValueError(f"state_num_frames must be >= 1, got {self.state_num_frames}")
        if self.state_history_frame_stride < 1:
            raise ValueError(
                f"state_history_frame_stride must be >= 1, got {self.state_history_frame_stride}"
            )
        if self.state_history_frame_interval_seconds <= 0:
            raise ValueError(
                "state_history_frame_interval_seconds must be positive, got "
                f"{self.state_history_frame_interval_seconds}"
            )
        if type(self.history_pause_max_steps) is not int or self.history_pause_max_steps < 0:
            raise ValueError("history_pause_max_steps must be a nonnegative integer")
        if self.history_pause_max_steps > 0 and not self.action_history_enabled:
            raise ValueError("history_pause_max_steps requires action_history_enabled=true")
        from .ee_reference_contract import EE_ONLY, LEGACY, command_memory_enabled, reference_only
        if self.ee_reference_input_mode not in {LEGACY, EE_ONLY}:
            raise ValueError("Unknown EE reference input protocol")
        if reference_only(self) and self.action_history_enabled:
            raise ValueError("EE-reference-only inputs require action_history_enabled=false")
        if reference_only(self) and (self.ee_delta_reference != "previous_command"
                                    or self.z1_action_representation != "ee_state_delta"):
            raise ValueError("EE-reference-only requires previous_command ee_state_delta")
        if command_memory_enabled(self) and self.state_action_encoding != "continuous":
            raise ValueError("action_history_enabled requires state_action_encoding='continuous'")
        if command_memory_enabled(self) and self.state_num_frames < 2:
            raise ValueError("action_history_enabled requires state_num_frames >= 2")
        if self.ee_delta_reference not in {"current_state", "previous_command"}:
            raise ValueError(f"Unsupported ee_delta_reference: {self.ee_delta_reference!r}")
        if self.ee_reference_fallback not in {"physical_state_v0", "supervision_mount_v1"}:
            raise ValueError(f"Unsupported EE reference fallback: {self.ee_reference_fallback!r}")
        if self.ee_delta_reference == "previous_command":
            if not command_memory_enabled(self):
                raise ValueError("previous_command EE reference requires action_history_enabled=true")
            if self.z1_action_representation != "ee_state_delta" or not self.action_predict_ee_pose:
                raise ValueError("previous_command EE reference requires ee_state_delta with EE output")
            from .action_history import action_history_schema
            from .b2_action_transform import DATASET_ACTION_NAMES

            if not set(DATASET_ACTION_NAMES[5:14]).issubset(action_history_schema(self)[0]):
                raise ValueError("previous_command EE reference requires all 9 EE history features")
        if command_memory_enabled(self):
            from .action_history import RESET_TARGET_NAMES, action_history_schema

            if self.action_history_ee_semantics is None:
                self.action_history_ee_semantics = (
                    "mode_reset_target_v2" if self.action_history_feature_names is None
                    or set(self.action_history_feature_names) & set(RESET_TARGET_NAMES) else "legacy_control_v0"
                )
            if self.action_history_ee_semantics not in {"active_only_v1", "legacy_control_v0", "mode_reset_target_v2"}:
                raise ValueError("Unknown action_history_ee_semantics")
            if self.action_history_ee_semantics in {"active_only_v1", "mode_reset_target_v2"}:
                from .b2_action_transform import CONTROL_EXTENDED_DATASET_ACTION_NAMES

                source_names = self.dataset_action_feature_names or CONTROL_EXTENDED_DATASET_ACTION_NAMES
                selected = action_history_schema(self)[0]
                needs_modes = any(name.startswith(("height_invariant_ee_", "arm_reset_joint_target_"))
                                  for name in selected)
                if needs_modes and not {"arm_teleop_inactive", "arm_reset"}.issubset(source_names):
                    raise ValueError("Mode-aware history requires recorded arm modes")
            if self.max_action_history_dim < 1:
                raise ValueError("max_action_history_dim must be positive")
            # Freeze defaults into the checkpoint so future command-schema
            # extensions cannot reinterpret an already-trained input projection.
            self.action_history_feature_names = list(action_history_schema(self)[0])
            if set(self.action_history_feature_names) & set(RESET_TARGET_NAMES):
                if self.action_history_ee_semantics != "mode_reset_target_v2":
                    raise ValueError("Reset target history requires mode_reset_target_v2")

    @staticmethod
    def canonical_camera_order(keys: list[str]) -> list[str]:
        """New models use body/base first, then a deterministic order."""
        return sorted(
            keys,
            key=lambda key: (
                "empty_camera_" in key,
                not key.rsplit(".", 1)[-1].startswith("base"),
                key,
            ),
        )

    @property
    def image_features(self) -> dict[str, PolicyFeature]:
        features = super().image_features
        if self.dataset_camera_keys is None:
            keys = self.canonical_camera_order(list(features))
        else:
            keys = list(self.dataset_camera_keys)
            if len(keys) != len(set(keys)):
                raise ValueError("Camera contract contains duplicate camera keys")
            missing = set(features) - set(keys)
            extra = set(keys) - set(features)
            # Synthetic empty cameras are added by validate_features, not datasets.
            empty = {f"{OBS_IMAGES}.empty_camera_{i}" for i in range(self.empty_cameras)}
            if extra or missing - empty:
                raise ValueError(
                    f"Camera contract disagrees with input_features: missing={missing}, extra={extra}"
                )
            keys.extend(sorted(missing))
        return {key: features[key] for key in keys}

    def restore_camera_metadata(self, metadata: dict) -> None:
        """Checkpoint metadata, never JSON object order, defines existing model inputs."""
        keys = metadata.get("observation", {}).get("camera_keys_in_model_order")
        if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
            raise ValueError("Checkpoint metadata is missing camera_keys_in_model_order")
        features = super().image_features
        if len(keys) != len(set(keys)) or set(keys) != set(features):
            raise ValueError("Checkpoint camera metadata disagrees with input_features")
        self.dataset_camera_keys = list(keys)
        # Also keep serialized feature order consistent for external consumers.
        self.input_features = {
            **{key: self.input_features[key] for key in keys},
            **{key: feature for key, feature in self.input_features.items() if key not in keys},
        }

    def restore_pretrained_metadata(self, model_id: str | Path, **download_kwargs) -> None:
        path = Path(model_id)
        if path.is_dir():
            metadata_path = path / PI05_DEPLOYMENT_METADATA_NAME
            if not metadata_path.is_file():
                if self.io_schema_resolved:
                    raise FileNotFoundError(f"Checkpoint is missing camera metadata: {metadata_path}")
                return
        elif isinstance(model_id, Path) or path.is_absolute() or str(model_id).startswith(("./", "../", "~/")):
            raise FileNotFoundError(f"Local checkpoint directory does not exist: {model_id}")
        else:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import EntryNotFoundError

            try:
                metadata_path = Path(
                    hf_hub_download(
                        repo_id=str(model_id), filename=PI05_DEPLOYMENT_METADATA_NAME, **download_kwargs
                    )
                )
            except EntryNotFoundError:
                if self.io_schema_resolved:
                    raise
                return
        self.restore_camera_metadata(json.loads(metadata_path.read_text(encoding="utf-8")))

    def validate_features(self) -> None:
        """Validate and set up input/output features."""
        for i in range(self.empty_cameras):
            key = OBS_IMAGES + f".empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, *self.image_resolution),  # Use configured image resolution
            )
            self.input_features[key] = empty_camera

        # Freeze a single explicit order before either training or inference.
        self.dataset_camera_keys = list(self.image_features)

        if OBS_STATE not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.max_state_dim,),  # Padded to max_state_dim
            )
            self.input_features[OBS_STATE] = state_feature

        if ACTION not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.max_action_dim,),  # Padded to max_action_dim
            )
            self.output_features[ACTION] = action_feature

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        if self.lr_scheduler_type == "constant_with_warmup":
            return ConstantWithWarmupSchedulerConfig(num_warmup_steps=self.scheduler_warmup_steps)
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    def ee_frame_metadata(self) -> dict:
        from lerobot.utils.ee_frames import EE_FRAME_CONTRACT, validate_ee_frame

        if self.model_ee_frame is None:
            return {}  # Exact compatibility with historical checkpoint metadata.
        return {"ee_frame_contract": EE_FRAME_CONTRACT,
                "model_ee_frame": validate_ee_frame(self.model_ee_frame)}

    def deployment_metadata(self) -> dict:
        """Return the complete, versioned deployment contract for this checkpoint."""
        from .action_history import action_history_schema

        control_hz = self.control_frequency_hz
        action_dt = None if control_hz is None else 1.0 / control_hz
        image_history_interval = self.mem_vit_frame_interval_seconds if self.mem_vit_enabled else None
        from .ee_reference_contract import command_memory_enabled, reference_only
        command_enabled = command_memory_enabled(self)
        ee_only = reference_only(self)
        continuous_state = self.state_action_encoding == "continuous"
        state_history_interval = self.state_history_frame_interval_seconds if continuous_state else None
        min_history_frames = (
            self.mem_vit_min_num_frames
            if self.mem_vit_min_num_frames is not None
            else self.mem_vit_num_frames
        )
        max_history_frames = (
            self.mem_vit_max_num_frames
            if self.mem_vit_max_num_frames is not None
            else self.mem_vit_num_frames
        )

        def json_value(value):
            if isinstance(value, Enum):
                return value.value
            if isinstance(value, dict):
                return {str(key): json_value(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [json_value(item) for item in value]
            return value

        rtc = None if self.rtc_config is None else json_value(asdict(self.rtc_config))
        # Old deployment contracts are compared exactly when resuming. Keep
        # defaults byte-for-byte equivalent in structure to those checkpoints.
        if rtc is not None and rtc.get("mode") == "inference":
            rtc.pop("mode")
        model_image_features = self.image_features
        camera_keys_in_model_order = list(model_image_features)
        image_features = {
            key: {
                "shape": list(model_image_features[key].shape),
                "type": model_image_features[key].type.value,
            }
            for key in camera_keys_in_model_order
        }
        return {
            "format": "lerobot.pi05.deployment",
            "version": 10 if self.model_ee_frame is None else 11,
            **self.ee_frame_metadata(),
            "policy": {
                "type": self.type,
                "paligemma_variant": self.paligemma_variant,
                "action_expert_variant": self.action_expert_variant,
                "dtype": self.dtype,
                "max_state_dim": self.max_state_dim,
                "max_action_dim": self.max_action_dim,
                "n_obs_steps": self.n_obs_steps,
                "empty_cameras": self.empty_cameras,
                "image_resolution": list(self.image_resolution),
                "tokenizer_max_length": self.tokenizer_max_length,
                "num_inference_steps": self.num_inference_steps,
                "rtc": rtc,
                **(
                    {"training_rtc": asdict(self.training_rtc_config)}
                    if self.training_rtc_config is not None and self.training_rtc_config.enabled
                    else {}
                ),
            },
            "timing": {
                "control_frequency_hz": control_hz,
                "action_dt_seconds": action_dt,
                "chunk_size_steps": self.chunk_size,
                "chunk_horizon_seconds": None if action_dt is None else self.chunk_size * action_dt,
                "execute_steps_per_inference": self.n_action_steps,
                "replan_interval_seconds": (None if action_dt is None else self.n_action_steps * action_dt),
            },
            "observation": {
                "camera_keys_in_model_order": camera_keys_in_model_order,
                "image_features": image_features,
                "state": {
                    "source_names": self.dataset_state_feature_names,
                    "switches": self.state_feature_switches(),
                    "selected_names": self.resolved_state_feature_names,
                    "selected_indices": self.state_feature_indices,
                    "encoding": ("continuous_memory_tokens" if continuous_state else "text_tokens"),
                },
            },
            "action": {
                "source_names": self.dataset_action_feature_names,
                "model_names": self.action_feature_names,
                "representation": self.b2_action_representation,
                "z1_representation": self.z1_action_representation,
                "ee_delta_rotation_representation": (
                    self.ee_delta_rotation_representation
                    if self.z1_action_representation in {"ee_delta", "ee_state_delta"}
                    else None
                ),
                "discrete_training_mode": self.discrete_action_training_mode,
                "reset_preset_selector": {
                    "enabled": self.action_predict_reset_preset,
                    "representation": "candidate_classification_v1",
                    "catalog": self.reset_preset_catalog if self.action_predict_reset_preset else [],
                    "legacy_default": "middle",
                },
                "ee_target_dataset_semantics": self.ee_target_dataset_semantics,
                "ee_supervision_source": self.ee_supervision_source,
                "ee_delta_supervision_mode": self.ee_delta_supervision_mode,
                "flow_loss_schema": self.action_loss_schema,
                "gripper_target_representation": self.gripper_target_representation,
                "arm_mode_encoding": (
                    {
                        "representation": "paired_flow_channels",
                        "channels": ["arm_teleop_inactive", "arm_reset"],
                        "states": {
                            "teleop": {"arm_teleop_inactive": 0, "arm_reset": 0},
                            "inactive": {"arm_teleop_inactive": 1, "arm_reset": 0},
                            "reset": {"arm_teleop_inactive": 0, "arm_reset": 1},
                        },
                        "invalid": {"arm_teleop_inactive": 1, "arm_reset": 1},
                        "training": "flow_matching_with_class_balanced_channel_loss",
                    }
                    if self.action_predict_arm_teleop_inactive
                    and self.discrete_action_training_mode == "continuous_flow"
                    else None
                ),
                "discrete_temporal_structure": (
                    {
                        "arm_mode": {
                            "states": ["ee", "inactive", "reset"],
                            "decoder": "linear_chain_crf",
                            "allowed_transitions": "all",
                        },
                        "gripper_target": {
                            "states": ["normalized_nonnegative", "normalized_negative"],
                            "decoder": "linear_chain_crf",
                        },
                        "task_complete": {
                            "decoder": "first_onset_hazard",
                            "true_is_absorbing": True,
                        },
                    }
                    if self.discrete_action_training_mode == "structured_temporal"
                    else None
                ),
                "trajectory_source": (
                    "body_twist_se2_integration_from_inference_time"
                    if self.b2_action_representation == "pose_delta"
                    else "body_twist"
                ),
                "global_pose_state_names": None,
                "global_pose_state_indices": None,
                "b2_pose_delta_reference": (
                    "inference_time_identity_pose" if self.b2_action_representation == "pose_delta" else None
                ),
                "b2_deployment_anchor": (
                    "actual_world_pose_at_source_step"
                    if self.b2_action_representation == "pose_delta"
                    else None
                ),
                "b2_rtc_prefix_reanchor": (
                    "old_anchor_targets_to_current_actual_world_pose"
                    if self.b2_action_representation == "pose_delta"
                    else None
                ),
                "b2_supervision_samples": (
                    "se2_pose_delta_t_to_t_plus_1_through_t_plus_chunk_size"
                    if self.b2_action_representation == "pose_delta"
                    else "body_twist_command_at_each_future_step"
                ),
                "ee_delta_reference": (
                    # Preserve legacy metadata exactly; v1 is explicitly saved
                    # below and never inferred from checkpoint dates.
                    # Reference selection and live positions are separate from
                    # each recording's installation used by training fallback.
                    ("inference_time_measured_height_invariant_ee_state"
                     if self.ee_delta_reference == "current_state"
                     else "last_visible_history_ee_command_or_measured_state")
                    if self.z1_action_representation == "ee_state_delta"
                    else (
                        "previous_joint_control_height_invariant_ee_target_for_each_step"
                        if self.ee_supervision_source == "control_action"
                        else "previous_recorded_height_invariant_ee_target_for_each_step"
                    )
                ),
                "ee_deployment_anchor": (
                    ("actual_ee_state_at_source_step" if self.ee_delta_reference == "current_state"
                     else "last_visible_history_ee_command_or_measured_state")
                    if self.z1_action_representation == "ee_state_delta"
                    else "executed_ee_target_at_source_step"
                ),
                "ee_rtc_prefix_reanchor": (
                    ("old_anchor_targets_to_current_actual_ee_state"
                     if self.ee_delta_reference == "current_state"
                     else "old_anchor_targets_to_last_visible_history_command_or_measured_state")
                    if self.z1_action_representation == "ee_state_delta"
                    else None
                ),
                **({"ee_reference_fallback": self.ee_reference_fallback,
                    "ee_live_position_frame": "physical_live_v1",
                    "ee_training_fallback": "measured_state_in_supervision_installation"}
                   if self.ee_reference_fallback == "supervision_mount_v1" else {}),
                "predict": {
                    "arm_teleop_inactive": self.action_predict_arm_teleop_inactive,
                    "arm_reset": self.action_predict_arm_reset,
                    "ee_pose": self.action_predict_ee_pose,
                    "gripper": self.action_predict_gripper,
                    "task_complete": self.action_predict_task_complete,
                    "task_blocked": self.action_predict_task_blocked,
                },
                "boolean_decoding": {
                    "threshold": 0.0,
                    "threshold_domain": "normalized_model_action_before_unnormalization",
                    "postprocessed_threshold": "inverse_normalization_of_zero",
                    "true_side": {
                        "arm_teleop_inactive": "positive",
                        "arm_reset": "positive",
                        "gripper_target": self.action_gripper_target_true_side,
                        "task_complete": "positive",
                        "task_blocked": "positive",
                    },
                    "output_values": {
                        "arm_teleop_inactive": {"false": 0.0, "true": 1.0},
                        "arm_reset": {"false": 0.0, "true": 1.0},
                        "gripper_target": {
                            "normalized_negative": self.action_gripper_negative_value,
                            "normalized_nonnegative": self.action_gripper_nonnegative_value,
                        },
                        "task_complete": {"false": 0.0, "true": 1.0},
                        "task_blocked": {"false": 0.0, "true": 1.0},
                    },
                },
                "task_complete_semantics": (
                    "explicit_true_in_the_terminal_stage_hold" if self.action_predict_task_complete else None
                ),
                "task_blocked_semantics": (
                    "instruction_precondition_is_not_satisfied_in_the_current_state"
                    if self.action_predict_task_blocked
                    else None
                ),
                "task_complete_deployment_behavior": (
                    "stop_before_executing_later_chunk_elements_at_first_true"
                    if self.action_predict_task_complete
                    else None
                ),
                "b2_pose_delta_deployment_decode": (
                    "differentiate_inference_time_relative_se2_poses_to_body_twist"
                    if self.b2_action_representation == "pose_delta"
                    else None
                ),
                "relative_actions": self.use_relative_actions,
                "relative_exclude_joints": self.relative_exclude_joints,
            },
            "memory": {
                "enabled": self.mem_vit_enabled or continuous_state or command_enabled,
                "state_action_encoding": self.state_action_encoding,
                "image": {
                    "enabled": self.mem_vit_enabled,
                    "sampling_frequency_hz": (
                        None if image_history_interval is None else 1.0 / image_history_interval
                    ),
                    "history_length_mode": (
                        "random_uniform_integer" if self.mem_vit_min_num_frames is not None else "fixed"
                    ),
                    "fixed_num_frames": (
                        self.mem_vit_num_frames if self.mem_vit_min_num_frames is None else None
                    ),
                    "min_num_frames": min_history_frames,
                    "max_num_frames": max_history_frames,
                    "frame_interval_seconds": image_history_interval,
                    "min_history_span_seconds": (
                        None
                        if image_history_interval is None
                        else (min_history_frames - 1)
                        * (
                            self.mem_vit_min_interval_seconds
                            if self.mem_vit_random_interval_sampling
                            else image_history_interval
                        )
                    ),
                    "max_history_span_seconds": (
                        None
                        if image_history_interval is None
                        else (max_history_frames - 1)
                        * (
                            self.mem_vit_max_interval_seconds
                            if self.mem_vit_random_interval_sampling
                            else image_history_interval
                        )
                    ),
                    **(
                        {
                            "training_interval_sampling": {
                                "mode": "hierarchical_truncated_normal",
                                "nominal_interval_seconds": image_history_interval,
                                "global_interval_std_seconds": self.mem_vit_global_interval_std_seconds,
                                "local_interval_std_seconds": self.mem_vit_local_interval_std_seconds,
                                "min_interval_seconds": self.mem_vit_min_interval_seconds,
                                "max_interval_seconds": self.mem_vit_max_interval_seconds,
                            }
                        }
                        if self.mem_vit_random_interval_sampling
                        else {}
                    ),
                },
                "state": {
                    "enabled": continuous_state,
                    **(
                        {"training_augmentation": {
                            "random_interval": True,
                            "random_visible_suffix": True,
                            "interval_range_nominal_multipliers": [0.5, 2.0],
                            "global_interval_std_nominal_multiplier": 0.25,
                            "local_interval_std_nominal_multiplier": 0.125,
                            "temporal_encoding": "actual_sampled_seconds",
                        }}
                        if self.state_history_augmentation else {}
                    ),
                    "sampling_frequency_hz": (
                        None if state_history_interval is None else 1.0 / state_history_interval
                    ),
                    "num_frames": self.state_num_frames if continuous_state else None,
                    "frame_interval_seconds": state_history_interval,
                    "history_span_seconds": (
                        None
                        if state_history_interval is None
                        else (self.state_num_frames - 1) * state_history_interval
                    ),
                },
                "action_history": {
                    "enabled": command_enabled,
                    **({"feature_names": list(action_history_schema(self)[0]),
                        "projection_input_dim": self.max_action_history_dim,
                        "ee_semantics": self.action_history_ee_semantics}
                       if command_enabled else {}),
                    "shares_state_sampling_clock": not ee_only,
                    "num_strictly_past_frames": (
                        (1 if ee_only else self.state_num_frames - 1) if command_enabled else 0
                    ),
                    **(
                        {
                            "input_mode": self.ee_reference_input_mode,
                            "historical_commands_enabled": False,
                            "random_mask": False,
                            "selection": "previous_control_step_active_ee_or_current_state",
                            "internal_lookup_num_frames": 1,
                            "non_ee_features": "zero_after_normalization",
                            "missing_command": "valid_measured_ee_reference",
                        }
                        if ee_only else {}
                    ),
                    "frame_interval_seconds": (
                        (1.0 / self.control_frequency_hz if ee_only else state_history_interval) if command_enabled else None
                    ),
                    "source_representation": (
                        ("dataset_executed_command" if self.ee_supervision_source == "control_action"
                         else "dataset_recorded_command") if command_enabled else None
                    ),
                    "includes_current_supervision": False,
                },
                "deployment_sampling_clock": "physical_time_before_current_observation",
                "episode_start_policy": "truncate_to_available_history_with_mask",
                "temporal_attention_every_layers": self.mem_vit_temporal_every,
                "use_original_vit_for_k1": self.mem_vit_use_original_for_k1,
            },
            "normalization": {key: json_value(value) for key, value in self.normalization_mapping.items()},
        }

    def state_feature_switches(self) -> dict[str, bool]:
        return {
            "arm_joint_positions": self.state_use_arm_joint_positions,
            "arm_joint_velocities": self.state_use_arm_joint_velocities,
            "arm_gripper_feedback": self.state_use_arm_gripper_feedback,
            "b2_joint_positions": self.state_use_b2_joint_positions,
            "b2_joint_velocities": self.state_use_b2_joint_velocities,
            "b2_trunk_pose": self.state_use_b2_trunk_pose,
            "b2_linear_velocity": self.state_use_b2_linear_velocity,
            "b2_angular_velocity": self.state_use_b2_angular_velocity,
        }

    def resolve_state_feature_names(self, dataset_names: list[str]) -> list[str]:
        """Resolve boolean state-group switches against named physical dataset dimensions."""

        def group_for(name: str) -> str | None:
            if name.startswith("arm_qd_"):
                return "arm_joint_velocities"
            if name.startswith("arm_q_"):
                return "arm_joint_positions"
            if name == "arm_gripper_feedback":
                return "arm_gripper_feedback"
            if name.startswith("b2_joint_pos_"):
                return "b2_joint_positions"
            if name.startswith("b2_joint_vel_"):
                return "b2_joint_velocities"
            if name in {"b2_trunk_roll", "b2_trunk_pitch", "b2_body_height"}:
                return "b2_trunk_pose"
            if name in {"b2_body_vx", "b2_body_vy", "b2_body_vz"}:
                return "b2_linear_velocity"
            if name in {"b2_body_wx", "b2_body_wy", "b2_body_wz"}:
                return "b2_angular_velocity"
            return None

        grouped_names: dict[str, list[str]] = {group: [] for group in self.state_feature_switches()}
        auxiliary_names = {"b2_position_x", "b2_position_y", "b2_yaw"}

        def is_auxiliary(name: str) -> bool:
            return (
                name in auxiliary_names
                or name.startswith("height_invariant_ee_state_")
                or name.startswith("continuous_height_invariant_ee_state_")
            )

        unknown_names = []
        for name in dataset_names:
            if is_auxiliary(name):
                continue
            group = group_for(name)
            if group is None:
                unknown_names.append(name)
            else:
                grouped_names[group].append(name)
        if unknown_names:
            raise ValueError(f"Unrecognized B2+Z1 state feature names: {unknown_names}")

        switches = self.state_feature_switches()
        missing_groups = [
            group for group, enabled in switches.items() if enabled and not grouped_names[group]
        ]
        if missing_groups:
            raise ValueError(f"Enabled state groups are absent from the dataset: {missing_groups}")
        selected_names = []
        for name in dataset_names:
            if is_auxiliary(name):
                continue
            group = group_for(name)
            assert group is not None
            if switches[group]:
                selected_names.append(name)
        return selected_names

    def _save_pretrained(self, save_directory: Path) -> None:
        super()._save_pretrained(save_directory)
        with (save_directory / PI05_DEPLOYMENT_METADATA_NAME).open("w") as f:
            json.dump(self.deployment_metadata(), f, indent=2)

    @property
    def reward_delta_indices(self) -> None:
        return None

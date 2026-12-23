# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
import builtins
import datetime as dt
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import draccus
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from lerobot import envs
from lerobot.optim import LRSchedulerConfig, OptimizerConfig
from lerobot.utils.constants import PRETRAINED_MODEL_DIR
from lerobot.utils.hub import HubMixin, find_latest_hub_checkpoint
from lerobot.utils.reset_presets import DEFAULT_RESET_UNKNOWN_TARGET_POLICY
from lerobot.utils.sample_weighting import SampleWeightingConfig

from . import parser
from .default import DatasetConfig, EvalConfig, JobConfig, PeftConfig, WandBConfig
from .policies import PreTrainedConfig
from .rewards import RewardModelConfig

TRAIN_CONFIG_NAME = "train_config.json"


def is_task_complete_deployment_metadata_extension(saved: dict[str, Any], current: dict[str, Any]) -> bool:
    """Return whether current only appends the task-complete action contract."""
    saved = json.loads(json.dumps(saved))
    current = json.loads(json.dumps(current))
    try:
        saved_action = saved["action"]
        current_action = current["action"]
        saved_predict = saved_action["predict"]
        current_predict = current_action["predict"]
        saved_names = list(saved_action["model_names"])
        current_names = list(current_action["model_names"])
    except (KeyError, TypeError):
        return False
    if saved_predict.get("task_complete") is not False:
        return False
    if current_predict.get("task_complete") is not True:
        return False
    if current_names not in (saved_names, [*saved_names, "task_complete"]):
        return False
    expected_completion_contract = {
        "task_complete_deployment_behavior": (
            None,
            "stop_before_executing_later_chunk_elements_at_first_true",
        ),
        "task_complete_semantics": (
            None,
            "explicit_true_in_the_terminal_stage_hold",
        ),
    }
    for key, (saved_value, current_value) in expected_completion_contract.items():
        if saved_action.get(key) != saved_value or current_action.get(key) != current_value:
            return False
        saved_action[key] = current_value
    saved_predict["task_complete"] = True
    saved_action["model_names"] = current_names
    return saved == current


def is_task_status_deployment_metadata_extension(saved: dict[str, Any], current: dict[str, Any]) -> bool:
    """Return whether current only appends optional flow-matched task status channels."""
    saved = json.loads(json.dumps(saved))
    current = json.loads(json.dumps(current))
    try:
        saved_action = saved["action"]
        current_action = current["action"]
        saved_predict = saved_action["predict"]
        current_predict = current_action["predict"]
        saved_names = list(saved_action["model_names"])
        current_names = list(current_action["model_names"])
    except (KeyError, TypeError):
        return False
    appended: list[str] = []
    contracts = {
        "task_complete": {
            "task_complete_semantics": "explicit_true_in_the_terminal_stage_hold",
            "task_complete_deployment_behavior": "stop_before_executing_later_chunk_elements_at_first_true",
        },
        "task_blocked": {
            "task_blocked_semantics": "instruction_precondition_is_not_satisfied_in_the_current_state",
        },
    }
    for name, expected_contract in contracts.items():
        old = bool(saved_predict.get(name, False))
        new = bool(current_predict.get(name, False))
        if old and not new:
            return False
        if new and not old:
            appended.append(name)
        saved_predict[name] = new
        for key, enabled_value in expected_contract.items():
            if current_action.get(key) != (enabled_value if new else None):
                return False
            saved_action[key] = current_action.get(key)
    if not appended or current_names != [*saved_names, *appended]:
        return False
    saved_action["model_names"] = current_names
    # New checkpoints explicitly serialize blocked decoding even when disabled.
    for container in ("boolean_decoding",):
        saved_container = saved_action.get(container)
        current_container = current_action.get(container)
        if isinstance(saved_container, dict) and isinstance(current_container, dict):
            for child in ("true_side", "output_values"):
                if isinstance(saved_container.get(child), dict) and isinstance(
                    current_container.get(child), dict
                ):
                    saved_container[child]["task_blocked"] = current_container[child].get("task_blocked")
    return saved == current


def is_training_loss_metadata_update(saved: dict[str, Any], current: dict[str, Any]) -> bool:
    """Return whether only the training-only flow-loss schema changed.

    The flow-loss schema is recorded for provenance but does not alter the
    model tensor or deployment I/O contract.  A resume may therefore change it
    only when the caller explicitly opts into an updated training objective.
    """
    saved = json.loads(json.dumps(saved))
    current = json.loads(json.dumps(current))
    try:
        saved_schema = saved["action"].pop("flow_loss_schema")
        current_schema = current["action"].pop("flow_loss_schema")
    except (KeyError, TypeError):
        return False
    supported = {"auto", "always", "group_balanced", "group_balanced_v2", "off", "uniform_valid"}
    return saved_schema in supported and current_schema in supported and saved == current


def is_ee_reference_fallback_metadata_update(saved: dict[str, Any], current: dict[str, Any]) -> bool:
    """Explicit v0-to-v1 label correction; no tensor or other I/O changes."""
    saved = json.loads(json.dumps(saved))
    current = json.loads(json.dumps(current))
    try:
        old, new = saved["action"], current["action"]
        if old.get("z1_representation") != "ee_state_delta":
            return False
        if old.pop("ee_reference_fallback", "physical_state_v0") != "physical_state_v0":
            return False
        if new.pop("ee_reference_fallback", None) != "supervision_mount_v1":
            return False
        if new.pop("ee_live_position_frame", None) != "physical_live_v1":
            return False
        if new.pop("ee_training_fallback", None) != "measured_state_in_supervision_installation":
            return False
        return saved == current
    except (KeyError, TypeError):
        return False


def is_ee_supervision_metadata_update(saved: dict[str, Any], current: dict[str, Any]) -> bool:
    """Allow a source-only fork; tensor layout, anchors and all other I/O stay fixed."""
    saved = json.loads(json.dumps(saved))
    current = json.loads(json.dumps(current))
    try:
        old = saved['action'].get('ee_supervision_source', 'control_action')
        new = current['action']['ee_supervision_source']
        if old == new or {old, new} != {'control_action', 'recorded_action'}:
            return False
        saved['action']['ee_supervision_source'] = new
        history = saved.get('memory', {}).get('action_history', {})
        if history.get('enabled'):
            expected = {'control_action': 'dataset_executed_command', 'recorded_action': 'dataset_recorded_command'}
            if history['source_representation'] != expected[old]:
                return False
            history['source_representation'] = expected[new]
        return saved == current
    except (KeyError, TypeError):
        return False


@dataclass
class MotionBalancedSamplingConfig:
    enabled: bool = False
    priority_fraction: float = 0.5
    ee_translation_threshold_m: float = 0.05
    ee_rotation_threshold_rad: float = 0.17453292519943295
    gripper_change_threshold: float = 0.5

    def validate(self) -> None:
        if not 0.0 < self.priority_fraction < 1.0:
            raise ValueError(
                "motion_balanced_sampling.priority_fraction must be strictly between 0 and 1, "
                f"got {self.priority_fraction}"
            )
        for name, value in (
            ("ee_translation_threshold_m", self.ee_translation_threshold_m),
            ("ee_rotation_threshold_rad", self.ee_rotation_threshold_rad),
            ("gripper_change_threshold", self.gripper_change_threshold),
        ):
            if value <= 0.0:
                raise ValueError(f"motion_balanced_sampling.{name} must be > 0, got {value}")


@dataclass
class StaticHorizonSamplingConfig:
    """Sampling weights for complete static action horizons.

    A terminal static horizon is a legal hold that continues to the end of an
    episode, including virtual right padding. An interior static horizon is a
    complete static chunk followed by later motion in the same episode.
    """

    enabled: bool = False
    interior_weight: float = 0.0
    terminal_weight: float = 1.0
    b2_tolerance: float = 1.0e-6
    gripper_tolerance: float = 1.0e-6

    def validate(self) -> None:
        if not 0.0 <= self.interior_weight <= 1.0:
            raise ValueError(
                f"static_horizon_sampling.interior_weight must be in [0, 1], got {self.interior_weight}"
            )
        if self.terminal_weight <= 0.0:
            raise ValueError(
                f"static_horizon_sampling.terminal_weight must be > 0, got {self.terminal_weight}"
            )
        for name, value in (
            ("b2_tolerance", self.b2_tolerance),
            ("gripper_tolerance", self.gripper_tolerance),
        ):
            if value < 0.0:
                raise ValueError(f"static_horizon_sampling.{name} must be >= 0, got {value}")


@dataclass
class DatasetMixtureSamplingConfig:
    """Sample logical source datasets from one losslessly merged dataset at fixed ratios.

    ``manifest_path`` points to JSON whose ``sources`` entries contain ``name``, ``weight`` and
    half-open ``episode_range`` fields.  Keeping the source membership beside the merged dataset
    avoids duplicating video while preserving explicit source-level sampling semantics.
    """

    enabled: bool = False
    manifest_path: str | None = None

    def validate(self) -> None:
        if self.enabled and not self.manifest_path:
            raise ValueError("dataset_mixture_sampling.manifest_path is required when enabled")


def _migrate_legacy_rabc_fields(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return migrated payload for legacy RA-BC fields, or None when no migration is needed."""
    legacy_fields = (
        "use_rabc",
        "rabc_progress_path",
        "rabc_kappa",
        "rabc_epsilon",
        "rabc_head_mode",
    )
    if not any(key in config for key in legacy_fields):
        return None

    migrated_config = dict(config)
    use_rabc = bool(migrated_config.pop("use_rabc", False))
    rabc_progress_path = migrated_config.pop("rabc_progress_path", None)
    rabc_kappa = migrated_config.pop("rabc_kappa", None)
    rabc_epsilon = migrated_config.pop("rabc_epsilon", None)
    rabc_head_mode = migrated_config.pop("rabc_head_mode", None)

    # New configs may already define sample_weighting explicitly. In that case,
    # legacy fields are ignored after being stripped from the payload.
    if migrated_config.get("sample_weighting") is None and use_rabc:
        sample_weighting: dict[str, Any] = {"type": "rabc"}
        if rabc_progress_path is not None:
            sample_weighting["progress_path"] = rabc_progress_path
        if rabc_kappa is not None:
            sample_weighting["kappa"] = rabc_kappa
        if rabc_epsilon is not None:
            sample_weighting["epsilon"] = rabc_epsilon
        if rabc_head_mode is not None:
            sample_weighting["head_mode"] = rabc_head_mode
        migrated_config["sample_weighting"] = sample_weighting

    return migrated_config


@dataclass
class TrainPipelineConfig(HubMixin):
    dataset: DatasetConfig
    env: envs.EnvConfig | None = None
    policy: PreTrainedConfig | None = None
    reward_model: RewardModelConfig | None = None
    # Set `dir` to where you would like to save all of the run outputs. If you run another training session
    # with the same value for `dir` its contents will be overwritten unless you set `resume` to true.
    output_dir: Path | None = None
    job_name: str | None = None
    # Set `resume` to true to resume a previous run. Pass `--config_path` pointing at either a local
    # checkpoint's train_config.json or a Hub repo id holding `checkpoints/<step>/` subtrees (the
    # latest checkpoint is downloaded and resumed from). Note that when resuming, the default behavior
    # is to use the configuration from the checkpoint, regardless of what's provided with the training
    # command at the time of resumption (CLI `--*` flags still override).
    resume: bool = False
    # Fresh configuration/optimizer/run; only trained model tensors and the step origin are reused.
    model_init_checkpoint: Path | None = None
    # Reuse only completed, identity-checked preprocessing; no learned or optimizer state.
    initialization_stats_path: Path | None = None
    reset_preset_sidecar: Path | None = None
    reset_preset_unknown_target_policy: str = DEFAULT_RESET_UNKNOWN_TARGET_POLICY
    # Resume model/optimizer state while intentionally rebuilding dataset-derived
    # normalization statistics from an explicitly overridden dataset.
    resume_with_updated_dataset: bool = False
    # Resume model/optimizer state while explicitly changing a training-only
    # objective such as the flow-loss aggregation schema. This never permits
    # changes to the model tensor or deployment I/O contract.
    resume_with_updated_training_objective: bool = False
    # Explicit input/label migration: retain tensors and training step, never
    # silently reinterpret a checkpoint as an EE-only inference artifact.
    resume_ee_reference_only: bool = False
    ee_reference_migration: dict[str, Any] | None = None
    # `seed` is used for training (eg: model initialization, dataset shuffling)
    # AND for the evaluation environments.
    seed: int | None = 1000
    # Set to True to use deterministic cuDNN algorithms for reproducibility.
    # This disables cudnn.benchmark and may reduce training speed by ~10-20 percent.
    cudnn_deterministic: bool = False
    # Number of workers for the dataloader.
    num_workers: int = 4
    batch_size: int = 8
    prefetch_factor: int = 4
    persistent_workers: bool = True
    steps: int = 100_000
    gradient_accumulation_steps: int = 1
    # Run policy in the simulation environment every N steps to measure reward/success (0 = disabled).
    env_eval_freq: int = 20_000
    log_freq: int = 200
    # Compute eval loss on held-out episodes every N steps (0 = disabled). Requires eval_split > 0.
    eval_steps: int = 0
    # Eval budget drawn from the training sampling policy on held-out recordings
    # (0 = an epoch-sized draw with the same weights, not natural frame mixing).
    max_eval_samples: int = 0
    # Run full action sampling and report unnormalized physical trajectory metrics on at most this
    # many validation observations (0 = disabled). Samples are divided evenly across phases/ranks.
    physical_eval_samples: int = 0
    tolerance_s: float = 1e-4
    save_checkpoint: bool = True
    # Checkpoint is saved every `save_freq` training iterations and after the last training step.
    save_freq: int = 20_000
    # Zero keeps every numbered checkpoint. Otherwise retain this many newest checkpoints and all
    # milestones divisible by `keep_checkpoint_every_n_steps`.
    keep_last_checkpoints: int = 0
    keep_checkpoint_every_n_steps: int = 0
    use_policy_training_preset: bool = True
    optimizer: OptimizerConfig | None = None
    scheduler: LRSchedulerConfig | None = None
    eval: EvalConfig = field(default_factory=EvalConfig)
    wandb: WandBConfig = field(default_factory=WandBConfig)
    peft: PeftConfig | None = None

    # Where to run training (local default, or an HF Jobs flavor). See JobConfig.
    job: JobConfig = field(default_factory=JobConfig)
    # Push each saved checkpoint to the Hub (policy.repo_id) as it is written, not
    # just the final model (useful to monitor progress mid-run). Optional; the
    # final model is pushed regardless. Works the same locally and remotely.
    save_checkpoint_to_hub: bool = False

    # Sample weighting configuration (e.g., for RA-BC training)
    sample_weighting: SampleWeightingConfig | None = None
    motion_balanced_sampling: MotionBalancedSamplingConfig = field(
        default_factory=MotionBalancedSamplingConfig
    )
    static_horizon_sampling: StaticHorizonSamplingConfig = field(default_factory=StaticHorizonSamplingConfig)
    dataset_mixture_sampling: DatasetMixtureSamplingConfig = field(
        default_factory=DatasetMixtureSamplingConfig
    )

    # Rename map for the observation to override the image and state keys
    rename_map: dict[str, str] = field(default_factory=dict)
    checkpoint_path: Path | None = field(init=False, default=None)

    @property
    def is_reward_model_training(self) -> bool:
        """True when the config targets a reward model rather than a policy."""
        return self.reward_model is not None

    @property
    def trainable_config(self) -> PreTrainedConfig | RewardModelConfig:
        """Return whichever config (policy or reward_model) is active."""
        if self.is_reward_model_training:
            return self.reward_model  # type: ignore[return-value]
        return self.policy  # type: ignore[return-value]

    def _resolve_pretrained_from_cli(self) -> None:
        """Resolve the pretrained source passed on the CLI into a loaded config.

        The pretrained paths (`--policy.path`, `--reward_model.path`) and
        `--config_path` are only recoverable by re-reading the CLI args: draccus
        has already consumed them by the time `validate()` runs, so they are not
        reflected on `self`. Exactly one source applies, in priority order:
        reward-model path, policy path, then resume.
        """
        reward_model_path = parser.get_path_arg("reward_model")
        policy_path = parser.get_path_arg("policy")

        if reward_model_path:
            cli_overrides = parser.get_cli_overrides("reward_model")
            self.reward_model = RewardModelConfig.from_pretrained(
                reward_model_path, cli_overrides=cli_overrides
            )
            self.reward_model.pretrained_path = str(Path(reward_model_path))
        elif policy_path:
            overrides = parser.get_yaml_overrides("policy") + (parser.get_cli_overrides("policy") or [])
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=overrides)
            self.policy.pretrained_path = Path(policy_path)
        elif self.resume:
            self._resolve_resume_checkpoint()

    def _resolve_resume_checkpoint(self) -> None:
        """Point the trainable config at the checkpoint named by `--config_path`.

        `config_path` is either a local path (to a checkpoint's train_config.json or its
        pretrained_model/ dir) or a Hub repo id. For a Hub repo, the latest checkpoint is downloaded
        into a fresh local run dir and resumed from there. The download is skipped when dispatching to
        an HF Job (`job.is_remote`): the pod performs it when it runs the resume locally, and
        `submit_to_hf` resolves the source repo for the remote command.
        """
        config_path = parser.parse_arg("config_path")
        if not config_path:
            raise ValueError(
                f"A config_path is expected when resuming a run. Please specify path to {TRAIN_CONFIG_NAME}"
            )

        if Path(config_path).resolve().exists():
            policy_dir = Path(config_path).parent
            self.checkpoint_path = policy_dir.parent
        elif self.job.is_remote:
            return
        else:
            from lerobot.common.train_utils import resolve_resume_checkpoint

            # `self.output_dir` was loaded from the checkpoint's config and points at the original
            # run's (now-absent) local dir. Resume into a fresh local dir instead, unless the user
            # passed --output_dir explicitly.
            cli_output_dir = parser.parse_arg("output_dir")
            if cli_output_dir:
                self.output_dir = Path(cli_output_dir)
            else:
                now = dt.datetime.now()
                self.output_dir = Path("outputs/train") / f"{now:%Y-%m-%d}/{now:%H-%M-%S}_resume"
            self.checkpoint_path = resolve_resume_checkpoint(config_path, self.output_dir)
            policy_dir = self.checkpoint_path / PRETRAINED_MODEL_DIR

        saved_train_config = policy_dir / TRAIN_CONFIG_NAME
        if saved_train_config.is_file() and not self.resume_with_updated_dataset:
            saved_dataset = json.loads(saved_train_config.read_text()).get("dataset", {})
            if saved_dataset.get("semantic_task_namespaces", []) != self.dataset.semantic_task_namespaces:
                raise ValueError("Resume task namespaces differ from checkpoint; explicitly fork with an updated dataset policy")
            if saved_dataset.get("semantic_task_source_groups", {}) != self.dataset.semantic_task_source_groups:
                raise ValueError("Resume task source groups differ from checkpoint; explicitly fork with an updated dataset policy")
            if self.dataset.semantic_task_namespaces:
                for key in ("semantic_state_instruction_matrix", "semantic_phase_weights"):
                    if saved_dataset[key] != getattr(self.dataset, key):
                        raise ValueError(f"Resume task sampling differs from checkpoint: {key}")
            saved_domains = json.loads(saved_train_config.read_text()).get("dataset", {}).get(
                "semantic_domain_weights", {}
            )
            if saved_domains != self.dataset.semantic_domain_weights:
                raise ValueError("Resume domain sampling differs from checkpoint; explicitly fork with an updated dataset policy")
            saved_instruction_domains = json.loads(saved_train_config.read_text()).get("dataset", {}).get(
                "semantic_instruction_domain_weights", {}
            )
            if saved_instruction_domains != self.dataset.semantic_instruction_domain_weights:
                raise ValueError("Resume instruction domain sampling differs from checkpoint; explicitly fork with an updated dataset policy")

        if self.policy is not None:
            self.policy.pretrained_path = policy_dir
            from lerobot.policies.pi05.ee_reference_contract import (
                EE_ONLY, assert_checkpoint_inference_supported, is_reference_only_migration,
            )
            if self.resume_ee_reference_only:
                source_policy = json.loads((policy_dir / "config.json").read_text())
                if (not source_policy.get("action_history_enabled")
                        or source_policy.get("ee_delta_reference") != "previous_command"):
                    raise ValueError("EE-reference migration requires an existing command-reference projection")
                if self.wandb.resume_training_run:
                    raise ValueError("EE-reference migration must use a new run identity")
                original_output = json.loads(saved_train_config.read_text()).get("output_dir")
                if (self.output_dir is None or Path(self.output_dir).exists()
                        or (original_output and Path(self.output_dir).resolve()==Path(original_output).resolve())):
                    raise ValueError("EE-reference migration requires a new output directory")
                self.policy.ee_reference_input_mode = EE_ONLY
                self.policy.action_history_enabled = False
                self.policy._ee_reference_migration_source = str(policy_dir)
                import hashlib
                source_step = json.loads((self.checkpoint_path / "training_state/training_step.json").read_text())["step"]
                self.ee_reference_migration = {
                    "format": "lerobot.ee_reference_migration.v1",
                    "source_checkpoint": str(self.checkpoint_path),
                    "source_step": source_step,
                    "source_config_sha256": hashlib.sha256((policy_dir / "config.json").read_bytes()).hexdigest(),
                    "source_metadata_sha256": hashlib.sha256((policy_dir / "pi05_deployment_metadata.json").read_bytes()).hexdigest(),
                    "target_input_mode": EE_ONLY,
                    "optimizer_scheduler_rng": "resume_unchanged",
                    "command_ee_normalization": "preserve_saved",
                    "dataset": "unchanged",
                }
                self.resume_with_updated_training_objective = True
            elif getattr(self.policy, "type", None) == "pi05":
                assert_checkpoint_inference_supported(policy_dir)
            deployment_metadata = getattr(self.policy, "deployment_metadata", None)
            if callable(deployment_metadata) and getattr(self.policy, "io_schema_resolved", False):
                metadata_path = policy_dir / "pi05_deployment_metadata.json"
                if not metadata_path.exists():
                    raise FileNotFoundError(
                        f"Resume checkpoint is missing required deployment metadata: {metadata_path}"
                    )
                with metadata_path.open() as f:
                    saved_metadata = json.load(f)
                from lerobot.utils.ee_frames import EE_FRAME_CONTRACT, checkpoint_ee_frame, resume_ee_frame

                saved_frame = checkpoint_ee_frame(saved_metadata)
                requested_frame = self.policy.model_ee_frame
                self.policy.model_ee_frame = resume_ee_frame(requested_frame, saved_metadata)
                self.policy.restore_camera_metadata(saved_metadata)
                current_metadata = deployment_metadata()
                from lerobot.policies.pi05.configuration_pi05 import PI05Config
                if isinstance(self.policy, PI05Config):
                    # Explicitly change only training augmentation. All other
                    # metadata, dataset, optimizer and W&B identity stay strict.
                    if parser.parse_arg("policy.state_history_augmentation") is not None:
                        saved_state = saved_metadata["memory"]["state"]
                        augmentation = current_metadata["memory"]["state"].get("training_augmentation")
                        if augmentation is None:
                            saved_state.pop("training_augmentation", None)
                        else:
                            saved_state["training_augmentation"] = augmentation
                if "ee_frame_contract" in current_metadata:
                    saved_metadata = dict(saved_metadata, ee_frame_contract=EE_FRAME_CONTRACT,
                                          model_ee_frame=saved_frame, version=current_metadata["version"])
                # Pre-selector checkpoints already mean reset -> middle. Match
                # inference compatibility without enabling or initializing a head.
                if "reset_preset_selector" not in saved_metadata["action"] and not self.policy.action_predict_reset_preset:
                    current_metadata["action"].pop("reset_preset_selector")
                metadata_matches = saved_metadata == current_metadata
                task_status_extension = (
                    self.resume_with_updated_dataset
                    and is_task_status_deployment_metadata_extension(saved_metadata, current_metadata)
                )
                training_loss_update = (
                    self.resume_with_updated_training_objective
                    and is_training_loss_metadata_update(saved_metadata, current_metadata)
                )
                source_update = (
                    self.resume_with_updated_dataset
                    and self.resume_with_updated_training_objective
                    and not self.wandb.resume_training_run
                    and is_ee_supervision_metadata_update(saved_metadata, current_metadata)
                )
                reference_update = (
                    self.resume_with_updated_dataset
                    and self.resume_with_updated_training_objective
                    and not self.wandb.resume_training_run
                    and is_ee_reference_fallback_metadata_update(saved_metadata, current_metadata)
                )
                input_migration = self.resume_ee_reference_only and is_reference_only_migration(saved_metadata,current_metadata)
                if not metadata_matches and not task_status_extension and not training_loss_update and not source_update and not reference_update and not input_migration:
                    raise ValueError("Resume checkpoint deployment metadata disagrees with policy config")
        if self.reward_model is not None:
            self.reward_model.pretrained_path = str(policy_dir)

    def validate(self) -> None:
        if self.resume_ee_reference_only and not self.resume:
            raise ValueError("EE-reference migration requires resume from a complete checkpoint")
        self._resolve_pretrained_from_cli()

        if self.policy is None and self.reward_model is None:
            raise ValueError(
                "Neither policy nor reward_model is configured. "
                "Please specify one with `--policy.path` or `--reward_model.path`."
            )

        active_cfg = self.trainable_config
        if active_cfg.type == "pi05":
            from lerobot.utils.ee_frames import validate_ee_frame

            # Checkpoint resolution above handles the historical resume fallback.
            if not self.resume and active_cfg.model_ee_frame is None:
                active_cfg.model_ee_frame = "physical"
            validate_ee_frame(active_cfg.model_ee_frame)
        if self.rename_map and active_cfg.pretrained_path is None:
            raise ValueError(
                "`rename_map` requires a pretrained policy checkpoint. "
                "Fresh initialization derives feature names from the current dataset, so no rename is applied."
            )

        if not self.job_name:
            if self.env is None:
                self.job_name = f"{active_cfg.type}"
            else:
                self.job_name = f"{self.env.type}_{active_cfg.type}"

        distributed_rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        if (
            not self.resume
            and distributed_rank == 0
            and isinstance(self.output_dir, Path)
            and self.output_dir.is_dir()
        ):
            raise FileExistsError(
                f"Output directory {self.output_dir} already exists and resume is {self.resume}. "
                f"Please change your output directory so that {self.output_dir} is not overwritten."
            )
        elif not self.output_dir:
            now = dt.datetime.now()
            train_dir = f"{now:%Y-%m-%d}/{now:%H-%M-%S}_{self.job_name}"
            self.output_dir = Path("outputs/train") / train_dir

        if isinstance(self.dataset.repo_id, list):
            raise NotImplementedError("LeRobotMultiDataset is not currently implemented.")

        if not self.use_policy_training_preset and (self.optimizer is None or self.scheduler is None):
            raise ValueError("Optimizer and Scheduler must be set when the policy presets are not used.")
        elif self.use_policy_training_preset and not self.resume:
            self.optimizer = active_cfg.get_optimizer_preset()
            self.scheduler = active_cfg.get_scheduler_preset()

        if self.eval_steps > 0 and self.dataset.eval_split == 0.0:
            raise ValueError("eval_steps > 0 requires dataset.eval_split > 0.0 to hold out eval data.")
        if self.physical_eval_samples < 0:
            raise ValueError(f"physical_eval_samples must be non-negative, got {self.physical_eval_samples}")
        if self.physical_eval_samples > 0 and self.eval_steps <= 0:
            raise ValueError("physical_eval_samples > 0 requires eval_steps > 0")
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}"
            )
        if self.keep_last_checkpoints < 0:
            raise ValueError(f"keep_last_checkpoints must be non-negative, got {self.keep_last_checkpoints}")
        if self.keep_checkpoint_every_n_steps < 0:
            raise ValueError(
                "keep_checkpoint_every_n_steps must be non-negative, "
                f"got {self.keep_checkpoint_every_n_steps}"
            )
        self.motion_balanced_sampling.validate()
        self.static_horizon_sampling.validate()
        if self.motion_balanced_sampling.enabled and self.static_horizon_sampling.enabled:
            raise ValueError("motion_balanced_sampling and static_horizon_sampling cannot both be enabled")
        self.dataset_mixture_sampling.validate()
        if self.dataset_mixture_sampling.enabled and self.dataset.streaming:
            raise ValueError("dataset mixture sampling is not supported for streaming datasets")

        # Remote runs auto-generate the repo_id in submit_to_hf (the policy may only be
        # resolved here, from --policy.path), so don't demand it up front for them.
        if (
            hasattr(active_cfg, "push_to_hub")
            and active_cfg.push_to_hub
            and not active_cfg.repo_id
            and not self.job.is_remote
        ):
            raise ValueError("'repo_id' argument missing. Please specify it to push the model to the hub.")

        if self.save_checkpoint_to_hub and not (self.policy is not None and self.policy.repo_id):
            raise ValueError("save_checkpoint_to_hub requires --policy.repo_id.")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """Keys for draccus pretrained-path loading."""
        return ["policy", "reward_model"]

    def to_dict(self) -> dict[str, Any]:
        return draccus.encode(self)  # type: ignore[no-any-return]  # because of the third-party library draccus uses Any as the return type

    def _save_pretrained(self, save_directory: Path) -> None:
        with open(save_directory / TRAIN_CONFIG_NAME, "w") as f, draccus.config_type("json"):
            draccus.dump(self, f, indent=4)

    @classmethod
    def from_pretrained(
        cls: builtins.type["TrainPipelineConfig"],
        pretrained_name_or_path: str | Path,
        *,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict[Any, Any] | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        **kwargs: Any,
    ) -> "TrainPipelineConfig":
        model_id = str(pretrained_name_or_path)
        config_file: str | None = None
        if Path(model_id).is_dir():
            if TRAIN_CONFIG_NAME in os.listdir(model_id):
                config_file = os.path.join(model_id, TRAIN_CONFIG_NAME)
            else:
                print(f"{TRAIN_CONFIG_NAME} not found in {Path(model_id).resolve()}")
        elif Path(model_id).is_file():
            config_file = model_id
        else:
            dl_kwargs = {
                "repo_id": model_id,
                "revision": revision,
                "cache_dir": cache_dir,
                "force_download": force_download,
                "proxies": proxies,
                "resume_download": resume_download,
                "token": token,
                "local_files_only": local_files_only,
            }
            try:
                config_file = hf_hub_download(filename=TRAIN_CONFIG_NAME, **dl_kwargs)
            except HfHubHTTPError as e:
                # No root train_config.json: this is a repo of periodic checkpoints from an
                # interrupted run. Fall back to the latest checkpoint's config so the run can be
                # resumed straight from the repo with `--config_path=<repo>`.
                latest = find_latest_hub_checkpoint(model_id, token=token, revision=revision)
                if latest is None:
                    raise FileNotFoundError(
                        f"{TRAIN_CONFIG_NAME} not found on the HuggingFace Hub in {model_id}"
                    ) from e
                config_file = hf_hub_download(
                    filename=f"{latest}/{PRETRAINED_MODEL_DIR}/{TRAIN_CONFIG_NAME}", **dl_kwargs
                )

        cli_args = kwargs.pop("cli_args", [])
        # Legacy RA-BC migration only applies to framework-saved checkpoints (always JSON).
        # Hand-written YAML/TOML configs are expected to use the current sample_weighting schema.
        if config_file is not None and config_file.endswith(".json"):
            with open(config_file) as f:
                config = json.load(f)
            migrated_config = _migrate_legacy_rabc_fields(config)
            # Missing in old saved configurations meant natural mixing, not the new default.
            if "dataset" in config and "semantic_domain_weights" not in config["dataset"]:
                if migrated_config is None:
                    migrated_config = config
                migrated_config["dataset"]["semantic_domain_weights"] = {}
            if migrated_config is not None:
                with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".json") as f:
                    json.dump(migrated_config, f)
                    config_file = f.name

        with draccus.config_type("json"):
            return draccus.parse(cls, config_file, args=cli_args)

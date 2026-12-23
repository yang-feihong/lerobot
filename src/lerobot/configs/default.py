#!/usr/bin/env python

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

from dataclasses import dataclass, field

from lerobot.transforms import ImageTransformsConfig
from lerobot.utils.import_utils import get_safe_default_video_backend

from .video import DEFAULT_DEPTH_UNIT, DEPTH_METER_UNIT, DEPTH_MILLIMETER_UNIT


@dataclass
class DatasetConfig:
    # You may provide a list of datasets here. `train.py` creates them all and concatenates them. Note: only data
    # keys common between the datasets are kept. Each dataset gets and additional transform that inserts the
    # "dataset_index" into the returned item. The index mapping is made according to the order in which the
    # datasets are provided.
    repo_id: str
    # Root directory for a concrete local dataset tree (e.g. 'dataset/path'). If None, local datasets are
    # looked up under $HF_LEROBOT_HOME/repo_id and Hub downloads use a revision-safe cache under $HF_LEROBOT_HOME/hub.
    root: str | None = None
    episodes: list[int] | None = None
    image_transforms: ImageTransformsConfig = field(default_factory=ImageTransformsConfig)
    revision: str | None = None
    use_imagenet_stats: bool = True
    video_backend: str = field(default_factory=get_safe_default_video_backend)
    image_source: str = "real"
    sim_image_manifest: str | None = None
    sim_image_root: str | None = None
    mixed_sim_probability: float = 0.5
    image_source_seed: int = 0
    # When True, RGB video frames are returned as uint8 tensors (0-255) instead of float32 (0.0-1.0).
    # This reduces memory and speeds up DataLoader IPC. The training pipeline handles the conversion.
    return_uint8: bool = False
    # Physical unit depth maps are dequantized to at load time: "mm" (millimeters) or "m" (metres).
    # Has no effect on datasets without depth cameras.
    depth_output_unit: str = DEFAULT_DEPTH_UNIT
    streaming: bool = False
    # Hash-threshold probability per immutable recording group (0.0 = disabled).
    eval_split: float = 0.0
    # Optional JSON mapping episode_index to multiple natural-language task variants.
    # If None, training auto-detects '<dataset.root>/meta/task_variants.json' when present.
    task_variants_path: str | None = None
    # When task variants are available, sample one variant per training sample.
    random_task_variant: bool = True
    # Kept for loading historical configs; evaluation shares the setting above.
    eval_task_variant: bool = False  # Legacy serialized field; loss validation follows random_task_variant.
    # Optional instruction-relative views over the same physical samples.
    # This supersedes task_variants_path when present without rewriting data.
    semantic_views_path: str | None = None
    random_semantic_view: bool = True
    # Training-only eligibility rule, applied per physical-frame/instruction pair.
    # Complete holds remain legal; B2=0 and arm inactive cannot supervise an incomplete goal.
    semantic_exclude_incomplete_static_starts: bool = True
    # Exact physical-state x canonical-instruction relations enabled for this
    # run.  This is the preferred interface; view-kind weights are retained
    # only for loading historical training configurations.
    semantic_state_instruction_matrix: dict[str, dict[str, dict[str, str]]] = field(default_factory=dict)
    semantic_view_kind_weights: dict[str, float] = field(default_factory=dict)
    # Optional physical phase selection over complete episodes.  The sidecar
    # owns the per-episode frame boundaries; these fields only select and
    # weight them for the current training run.
    semantic_phases: list[str] = field(default_factory=list)
    semantic_phase_weights: dict[str, float] = field(default_factory=dict)
    semantic_source_weights: dict[str, float] = field(default_factory=dict)
    # Non-empty only for task-balanced presets; episodes declare task_family.
    semantic_task_namespaces: list[str] = field(default_factory=list)
    # Optional explicit identity declaration for accepted, untagged sidecars.
    semantic_task_source_groups: dict[str, list[str]] = field(default_factory=dict)
    # None: automatic 3:1 in mixed cells, single-domain cells use their available domain.
    # Explicit {} retains natural mixing (including historical checkpoints).
    semantic_domain_weights: dict[str, float] | None = None
    semantic_instruction_domain_weights: dict[str, dict[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from lerobot.data_domains import validate_domain_weights, validate_instruction_domain_weights
        from lerobot.semantic_tasks import validate_task_matrix

        validate_task_matrix(self.semantic_task_namespaces, self.semantic_state_instruction_matrix,
                             self.semantic_task_source_groups)

        validate_domain_weights(self.semantic_domain_weights)
        validate_instruction_domain_weights(
            self.semantic_instruction_domain_weights, self.semantic_domain_weights,
            self.semantic_state_instruction_matrix,
        )
        if self.semantic_domain_weights and not self.semantic_state_instruction_matrix:
            raise ValueError("dataset.semantic_domain_weights requires a state/instruction matrix")
        if self.image_source not in ("real", "sim", "mixed"):
            raise ValueError(f"dataset.image_source must be real, sim or mixed, got {self.image_source!r}")
        if self.image_source != "real" and (self.sim_image_manifest is None or self.sim_image_root is None):
            raise ValueError(
                "dataset.sim_image_manifest and dataset.sim_image_root are required "
                f"for image_source={self.image_source!r}"
            )
        if not 0.0 <= self.mixed_sim_probability <= 1.0:
            raise ValueError("dataset.mixed_sim_probability must be in [0, 1]")
        if self.streaming and self.image_source != "real":
            raise ValueError("Simulator image sources are not supported by streaming datasets")
        if self.depth_output_unit not in (DEPTH_METER_UNIT, DEPTH_MILLIMETER_UNIT):
            raise ValueError(
                f"depth_output_unit must be '{DEPTH_METER_UNIT}' or '{DEPTH_MILLIMETER_UNIT}', got {self.depth_output_unit!r}"
            )
        if not (0.0 <= self.eval_split < 1.0):
            raise ValueError(f"eval_split must be in [0.0, 1.0), got {self.eval_split}")
        if len(self.semantic_phases) != len(set(self.semantic_phases)):
            raise ValueError("dataset.semantic_phases contains duplicates")
        if self.semantic_view_kind_weights:
            if any(
                not key or not isinstance(value, (int, float)) or value < 0.0
                for key, value in self.semantic_view_kind_weights.items()
            ):
                raise ValueError(
                    "dataset.semantic_view_kind_weights requires non-empty keys and non-negative weights"
                )
            if not any(value > 0.0 for value in self.semantic_view_kind_weights.values()):
                raise ValueError("dataset.semantic_view_kind_weights must enable at least one view kind")
        if self.semantic_state_instruction_matrix and self.semantic_view_kind_weights:
            raise ValueError(
                "dataset.semantic_state_instruction_matrix and semantic_view_kind_weights are mutually exclusive"
            )
        for state, instructions in self.semantic_state_instruction_matrix.items():
            if not state or not isinstance(instructions, dict) or not instructions:
                raise ValueError(
                    "dataset.semantic_state_instruction_matrix requires non-empty states and instructions"
                )
            for intent, relation in instructions.items():
                if not intent or not isinstance(relation, dict):
                    raise ValueError(
                        "dataset.semantic_state_instruction_matrix has an invalid instruction relation"
                    )
                if set(relation) != {"status", "action_supervision", "completion_boundary"}:
                    raise ValueError(
                        "dataset.semantic_state_instruction_matrix relations require status, "
                        "action_supervision and completion_boundary"
                    )
                if relation["status"] not in {"active", "complete", "blocked"}:
                    raise ValueError("semantic instruction relation has an invalid status")
                if relation["action_supervision"] not in {"demonstrated", "hold"}:
                    raise ValueError("semantic instruction relation has invalid action_supervision")
                if relation["completion_boundary"] not in {
                    "none",
                    "state_end",
                    "goal_end",
                    "future_goal_end",
                }:
                    raise ValueError("semantic instruction relation has invalid completion_boundary")
        if self.semantic_phase_weights and set(self.semantic_phase_weights) != set(self.semantic_phases):
            raise ValueError("dataset.semantic_phase_weights must exactly match dataset.semantic_phases")
        for name, weights in (
            ("semantic_phase_weights", self.semantic_phase_weights),
            ("semantic_source_weights", self.semantic_source_weights),
        ):
            if any(not key or value <= 0.0 for key, value in weights.items()):
                raise ValueError(f"dataset.{name} requires non-empty keys and positive weights")
        if self.semantic_phases and self.semantic_views_path is None:
            raise ValueError("dataset.semantic_phases requires dataset.semantic_views_path")
        if self.semantic_view_kind_weights and self.semantic_views_path is None:
            raise ValueError("dataset.semantic_view_kind_weights requires dataset.semantic_views_path")
        if self.semantic_state_instruction_matrix and self.semantic_views_path is None:
            raise ValueError("dataset.semantic_state_instruction_matrix requires dataset.semantic_views_path")
        if self.semantic_state_instruction_matrix and set(self.semantic_state_instruction_matrix) != set(
            self.semantic_phases
        ):
            raise ValueError(
                "dataset.semantic_state_instruction_matrix keys must exactly match dataset.semantic_phases"
            )
        if self.semantic_source_weights and not self.semantic_phases:
            raise ValueError("dataset.semantic_source_weights requires dataset.semantic_phases")
        if self.episodes is not None:
            if any(ep < 0 for ep in self.episodes):
                raise ValueError(
                    f"Episode indices must be non-negative, got: {[ep for ep in self.episodes if ep < 0]}"
                )
            if len(self.episodes) != len(set(self.episodes)):
                duplicates = sorted({ep for ep in self.episodes if self.episodes.count(ep) > 1})
                raise ValueError(f"Episode indices contain duplicates: {duplicates}")


@dataclass
class WandBConfig:
    enable: bool = False
    # Model artifacts are opt-in. Training metrics and system curves are still logged.
    disable_artifact: bool = True
    project: str = "lerobot"
    entity: str | None = None
    notes: str | None = None
    run_id: str | None = None
    # Continue the checkpoint's W&B run unless this resume intentionally forks
    # into a distinct experiment.
    resume_training_run: bool = True
    mode: str | None = None  # Allowed values: 'online', 'offline' 'disabled'. Defaults to 'online'
    add_tags: bool = True  # If True, save configuration as tags in the WandB run.
    # Optional user-maintained tags. Automatically derived comparability tags
    # (stages, memory, action schema, image source) are added separately.
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if any(not isinstance(tag, str) or not tag.strip() for tag in self.tags):
            raise ValueError("wandb.tags must contain only non-empty strings")


@dataclass
class EvalConfig:
    n_episodes: int = 50
    # `batch_size` specifies the number of environments to use in a gym.vector.VectorEnv.
    # Set to 0 for auto-tuning based on available CPU cores and n_episodes.
    batch_size: int = 0
    # `use_async_envs` specifies whether to use asynchronous environments (multiprocessing).
    # Defaults to True; automatically downgraded to SyncVectorEnv when batch_size=1.
    use_async_envs: bool = True
    # Whether to record eval rollouts as a LeRobot dataset on disk.
    recording: bool = False
    # If set, push recorded eval datasets to the Hub under this repo id (one repo per task,
    # suffixed by task and env index). Requires recording=true.
    recording_repo_id: str | None = None
    # Whether the pushed recording repositories should be private.
    recording_private: bool = False

    def __post_init__(self) -> None:
        if self.recording_repo_id is not None and not self.recording:
            raise ValueError("eval.recording_repo_id requires eval.recording=true.")
        if self.batch_size == 0:
            self.batch_size = self._auto_batch_size()
        if self.batch_size > self.n_episodes:
            self.batch_size = self.n_episodes

    def _auto_batch_size(self) -> int:
        """Pick batch_size based on CPU cores, capped by n_episodes."""
        import math
        import os

        cpu_cores = os.cpu_count() or 4
        # Each async env worker needs ~1 core; leave headroom for main process + inference.
        by_cpu = max(1, math.floor(cpu_cores * 0.7))
        return min(by_cpu, self.n_episodes, 64)


@dataclass
class PeftConfig:
    # PEFT offers many fine-tuning methods, layer adapters being the most common and currently also the most
    # effective methods so we'll focus on those in this high-level config interface.

    # Either a string (module name suffix or 'all-linear'), a list of module name suffixes or a regular expression
    # describing module names to target with the configured PEFT method. Some policies have a default value for this
    # so that you don't *have* to choose which layers to adapt but it might still be worthwhile depending on your case.
    target_modules: list[str] | str | None = None

    # Names/suffixes of modules to fully fine-tune and store alongside adapter weights. Useful for layers that are
    # not part of a pre-trained model (e.g., action state projections). Depending on the policy this defaults to layers
    # that are newly created in pre-trained policies. If you're fine-tuning an already trained policy you might want
    # to set this to `[]`. Corresponds to PEFT's `modules_to_save`.
    full_training_modules: list[str] | None = None

    # The PEFT (adapter) method to apply to the policy. Needs to be a valid PEFT type.
    method_type: str = "LORA"

    # Adapter initialization method. Look at the specific PEFT adapter documentation for defaults.
    init_type: str | None = None

    # We expect that all PEFT adapters are in some way doing rank-decomposition therefore this parameter specifies
    # the rank used for the adapter. In general a higher rank means more trainable parameters and closer to full
    # fine-tuning.
    r: int = 16

    # Alpha parameter for LoRA scaling (scaling = lora_alpha / r).
    # In general, a higher alpha means stronger adaptation signal.
    # If None, the PEFT library defaults to alpha=8, which may dampen high-rank adapters.
    # Common values are r (alpha == rank) or 2*r.
    lora_alpha: int | None = None


@dataclass
class JobConfig:
    # Where training runs. None (omitted) or "local" runs on this machine.
    # Any other value is an HF Jobs flavor and submits the run to HF Jobs.
    # List available flavors + pricing with `hf jobs hardware` command.
    target: str | None = None
    # Runtime image for the remote job (ignored for local runs).
    image: str = "huggingface/lerobot-gpu:latest"
    # Max wall-clock for the remote job as an HF Jobs duration string (e.g. "2h").
    # Defaults to "2d": We pass an explicit, generous cap instead. Set a smaller
    # value to fail fast, or a larger one for long runs.
    timeout: str | None = "2d"
    # Submit and exit instead of streaming the job logs in the foreground.
    detach: bool = False
    # Extra tags attached to the HF job and to any dataset this run pushes to the
    # Hub. A "lerobot" tag is always added; e.g. --job.tags '["lelab"]' adds more.
    tags: list[str] = field(default_factory=list)

    # Two entry points to the same predicate: the staticmethod tests a raw target string
    # straight from argv (before any JobConfig exists, to decide dispatch early), while the
    # property is the ergonomic accessor for code that already holds a config instance.
    @staticmethod
    def is_remote_target(target: str | None) -> bool:
        """True when `target` names an HF Jobs flavor rather than a local run."""
        return target not in (None, "local")

    @property
    def is_remote(self) -> bool:
        """True when training should run on HF Jobs rather than this machine."""
        return self.is_remote_target(self.target)

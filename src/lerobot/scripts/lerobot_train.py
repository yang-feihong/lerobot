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
"""Train a policy.

Requires: pip install 'lerobot[training]'  (includes dataset + accelerate + wandb extras)
"""

import dataclasses
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from collections.abc import Callable
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from pprint import pformat
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from accelerate import Accelerator

import numpy as np
import torch
from termcolor import colored
from torch.optim import Optimizer
from tqdm import tqdm

from lerobot.common.data_loader import training_worker_context
from lerobot.common.distributed_preprocessing import run_main_process_preprocessing
from lerobot.common.train_utils import (
    gather_fsdp_state_dicts,
    get_step_checkpoint_dir,
    get_step_identifier,
    load_fsdp_optimizer_state,
    load_training_batch_size,
    load_training_num_processes,
    load_training_state,
    prune_checkpoints,
    push_checkpoint_to_hub,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.common.training_flight_recorder import TrainingFlightRecorder, record_training_stage
from lerobot.common.wandb_utils import WandBLogger
from lerobot.configs import JobConfig, parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import EpisodeAwareSampler, compute_sampler_state
from lerobot.datasets.episode_split import load_recording_ids, split_manifest, validate_resume_split
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.datasets.mixture_sampling import load_dataset_mixture_manifest
from lerobot.datasets.motion_balanced_sampling import build_motion_priority_pool
from lerobot.datasets.semantic_views import (
    apply_semantic_views_to_batch,
    load_semantic_views,
    semantic_pair_probabilities,
    semantic_phase_sampling_groups,
    semantic_relation_sampling_groups,
    semantic_status_priors,
    semantic_view_matches_relation,
    semantic_view_start_allowed,
    with_incomplete_static_start_filter,
    with_semantic_temporal_filter,
    with_stage_entry_lookback,
)
from lerobot.datasets.static_horizon_sampling import build_static_horizon_pool
from lerobot.envs import close_envs, make_env, make_env_pre_post_processors
from lerobot.jobs import submit_to_hf
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies import PreTrainedPolicy, make_policy, make_pre_post_processors
from lerobot.policies.pi05.b2_action_transform import EE_DELTA_VALID_KEY
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.ee_reference_contract import command_lookup_frames, command_memory_enabled
from lerobot.policies.pi05.history_pause import augment_history_pause
from lerobot.policies.pi05.physical_validation import (
    physical_action_metric_sums,
    physical_metric_names,
)
from lerobot.policies.pi05.transformed_action_stats import (
    PI05_TRANSFORMED_ACTION_STATS_NAME,
    assert_transformed_action_stats_equal,
    compute_transformed_action_stats,
    is_task_status_schema_extension,
    load_transformed_action_stats,
    restore_immutable_initialization_statistics,
    restore_immutable_resume_statistics,
    save_transformed_action_stats,
    transformed_action_schemas_equal,
    transformed_action_stats_ee_valid_count,
    validate_transformed_action_stats,
)
from lerobot.processor import NormalizerProcessorStep, PolicyProcessorPipeline, UnnormalizerProcessorStep
from lerobot.rewards import make_reward_pre_post_processors
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.utils.constants import ACTION, PRETRAINED_MODEL_DIR
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import (
    cycle,
    format_big_number,
    has_method,
    init_logging,
    inside_slurm,
)

from .lerobot_eval import eval_policy_all

CHECKPOINT_SAVE_RETRY_INTERVAL_S = 10 * 60


def _run_checkpoint_save_with_retry(
    checkpoint_dir: Path,
    save_once: Callable[[], None],
    *,
    retry_interval_s: float = CHECKPOINT_SAVE_RETRY_INTERVAL_S,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Run a complete checkpoint write, retrying non-CUDA failures indefinitely.

    The numbered checkpoint directory is treated as an incomplete transaction
    until ``save_once`` returns.  A failed attempt is removed before retrying so
    stale or truncated files cannot be mistaken for a valid checkpoint.  The
    caller is responsible for placing a distributed barrier after this helper;
    non-writing ranks then wait while rank 0 retries.

    ``Exception`` is deliberately caught instead of ``BaseException`` so an
    operator can still terminate training with KeyboardInterrupt/SystemExit.
    Fatal CUDA runtime errors escape to the process-level recovery supervisor.
    """
    attempt = 1
    while True:
        try:
            if checkpoint_dir.is_symlink():
                checkpoint_dir.unlink()
            elif checkpoint_dir.exists():
                logging.warning(
                    "Removing incomplete checkpoint directory before save attempt %d: %s",
                    attempt,
                    checkpoint_dir,
                )
                shutil.rmtree(checkpoint_dir)

            save_once()
            if attempt > 1:
                logging.info(
                    "Checkpoint save succeeded on attempt %d: %s",
                    attempt,
                    checkpoint_dir,
                )
            return
        except Exception as error:
            # A poisoned CUDA context cannot serialize safely. Leave the incomplete
            # directory uncommitted and let the process supervisor load the previous ckpt.
            if isinstance(error, RuntimeError) and "CUDA error:" in str(error):
                raise
            logging.exception(
                "Checkpoint save attempt %d failed for %s; retrying in %.0f seconds with no retry limit",
                attempt,
                checkpoint_dir,
                retry_interval_s,
            )
            try:
                if checkpoint_dir.is_symlink():
                    checkpoint_dir.unlink()
                elif checkpoint_dir.exists():
                    shutil.rmtree(checkpoint_dir)
            except Exception:
                logging.exception(
                    "Failed to clean incomplete checkpoint %s; cleanup will be retried",
                    checkpoint_dir,
                )
            sleep_fn(retry_interval_s)
            attempt += 1


def _configure_quantile_fallback_for_training(
    preprocessor: PolicyProcessorPipeline,
    postprocessor: PolicyProcessorPipeline,
    *,
    resume: bool,
    is_reward_model_training: bool,
) -> None:
    """Use robust quantile scales for new policies, preserving checkpoint semantics on resume."""
    if resume or is_reward_model_training:
        return

    for pipeline in (preprocessor, postprocessor):
        for step in pipeline.steps:
            if isinstance(step, NormalizerProcessorStep | UnnormalizerProcessorStep):
                step.quantile_fallback_to_min_max = True


def _unnormalize_physical_action(
    normalized: torch.Tensor, postprocessor: PolicyProcessorPipeline
) -> torch.Tensor:
    """Undo action normalization without applying deployment-side representation conversion."""
    transition = postprocessor.to_transition(normalized)
    found = False
    for processor_step in postprocessor.steps:
        transition = processor_step(transition)
        if isinstance(processor_step, UnnormalizerProcessorStep):
            found = True
            break
    if not found:
        raise ValueError("Physical validation requires an action unnormalizer")
    action = postprocessor.to_output(transition)
    if not isinstance(action, torch.Tensor):
        raise ValueError("Action unnormalizer did not return a tensor")
    if action.ndim == 2:
        action = action.unsqueeze(1)
    if action.ndim != 3:
        raise ValueError(f"Expected unnormalized [B, H, A] actions, got {tuple(action.shape)}")
    return action.to(dtype=torch.float32)


def _slice_physical_eval_batch(batch: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    """Select batch rows while preserving processor metadata that is not batch-shaped."""
    selected: dict[str, Any] = {}
    batch_size = len(batch.get("task", []))
    if not batch_size:
        episode_index = batch.get("episode_index")
        if not isinstance(episode_index, torch.Tensor):
            raise ValueError("Physical validation batch has no batch-shaped task or episode_index")
        batch_size = int(episode_index.shape[0])
    index = torch.as_tensor(indices, dtype=torch.long)
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == batch_size:
            selected[key] = value.index_select(0, index.to(value.device))
        elif isinstance(value, list) and len(value) == batch_size:
            selected[key] = [value[i] for i in indices]
        elif isinstance(value, tuple) and len(value) == batch_size and key != "loss_semantic_names":
            selected[key] = tuple(value[i] for i in indices)
        else:
            selected[key] = value
    return selected


def _physical_eval_groups(
    batch: dict[str, Any],
    *,
    semantic_views,
    episode_semantic_lookup: torch.Tensor | None,
    semantic_names: tuple[str, ...],
) -> list[str]:
    """Resolve stable physical-stage labels independently of natural-language intent/status."""
    episode_indices = torch.as_tensor(batch["episode_index"]).reshape(-1).tolist()
    frame_indices = torch.as_tensor(batch["frame_index"]).reshape(-1).tolist()
    if semantic_views is not None:
        labels = []
        physical = semantic_views.physical_segments or semantic_views.segments
        for episode, frame in zip(episode_indices, frame_indices, strict=True):
            matches = [
                segment.phase
                for segment in physical.get(int(episode), ())
                if segment.frame_start <= int(frame) < segment.frame_stop
            ]
            if len(matches) != 1:
                raise ValueError(
                    "Physical validation requires exactly one stage per frame: "
                    f"episode={episode}, frame={frame}, matches={matches}"
                )
            labels.append(matches[0])
        return labels
    if episode_semantic_lookup is None:
        return ["all"] * len(episode_indices)
    ids = episode_semantic_lookup[torch.as_tensor(episode_indices, dtype=torch.long)].tolist()
    return [semantic_names[int(index)] for index in ids]


def _select_physical_eval_indices(
    eval_dataset,
    eval_ds,
    *,
    max_samples: int,
    semantic_views,
    episode_semantic_lookup: torch.Tensor | None,
    semantic_names: tuple[str, ...],
) -> set[int]:
    """Select a deterministic, time-spread and stage-balanced physical validation subset."""
    if max_samples <= 0:
        return set()
    relative_indices = (
        [int(index[0] if isinstance(index, tuple) else index) for index in eval_ds.indices]
        if isinstance(eval_ds, torch.utils.data.Subset)
        else list(range(len(eval_dataset)))
    )
    columns = eval_dataset.hf_dataset.select(relative_indices).select_columns(
        ["index", "episode_index", "frame_index"]
    )
    batch = columns[:]
    labels = _physical_eval_groups(
        batch,
        semantic_views=semantic_views,
        episode_semantic_lookup=episode_semantic_lookup,
        semantic_names=semantic_names,
    )
    groups: dict[str, list[int]] = {}
    for absolute_index, label in zip(batch["index"], labels, strict=True):
        groups.setdefault(label, []).append(int(absolute_index))
    if not groups:
        return set()
    group_names = sorted(groups)
    exact_quota = max_samples / len(group_names)
    quotas = dict.fromkeys(group_names, int(np.floor(exact_quota)))
    for name in group_names[: max_samples - sum(quotas.values())]:
        quotas[name] += 1
    selected: set[int] = set()
    for name in group_names:
        candidates = groups[name]
        quota = min(quotas[name], len(candidates))
        if quota:
            positions = np.linspace(0, len(candidates) - 1, num=quota, dtype=np.int64)
            selected.update(candidates[position] for position in positions.tolist())
    return selected


def _merge_physical_metric_sums(
    target: dict[str, dict[str, list[float]]],
    group: str,
    values: dict[str, tuple[float, int]],
) -> None:
    group_values = target[group]
    for name, (metric_sum, count) in values.items():
        group_values[name][0] += metric_sum
        group_values[name][1] += count


def _wandb_train_metrics(
    tracker_metrics: dict[str, int | float],
    policy_metrics: dict[str, Any] | None,
    action_names: list[str] | None,
) -> dict[str, int | float]:
    grouped: dict[str, int | float] = {}
    tracker_groups = {
        "loss": "overview/train_loss",
        "steps": "training_progress/optimizer_steps",
        "samples": "training_progress/samples",
        "episodes": "training_progress/episode_equivalents",
        "epochs": "training_progress/epochs",
        "lr": "optimization/learning_rate",
        "grad_norm": "optimization/gradient_norm",
        "update_s": "performance/update_seconds",
        "dataloading_s": "performance/dataloading_seconds",
        "samples_per_s": "performance/samples_per_second",
        "gpu_mem_gb": "performance/gpu_memory_gb",
        "task_variant_applied": "data/task_variants_applied",
    }
    for source, destination in tracker_groups.items():
        if source in tracker_metrics:
            grouped[destination] = tracker_metrics[source]
    for key, value in tracker_metrics.items():
        if key.startswith("loss_contribution/train/") and isinstance(value, int | float):
            grouped[key] = value
        elif key not in tracker_groups and isinstance(value, int | float):
            grouped[f"training_progress/{key}"] = value
    if not policy_metrics:
        return grouped

    prefix_groups = {
        "continuous_mask_frac/": "continuous_action/mask_fraction/",
        "discrete_loss/": "discrete_action/loss/",
        "discrete_accuracy/": "discrete_action/accuracy/",
        "arm_mode_frac/": "discrete_action/target_fraction/arm_mode_",
        "gate_loss/": "discrete_action/legacy_flow_loss/",
        "gate_true_frac/": "discrete_action/target_fraction/",
        "gate_global_true_frac/": "discrete_action/global_target_fraction/",
        "gate_weight/": "discrete_action/class_weight/",
        "loss_contribution/": "loss_contribution/train/",
        "loss_mean/": "loss_mean/train/",
        "loss_weight_fraction/": "loss_weight_fraction/train/",
        "loss_semantic_fraction/": "loss_semantic_fraction/train/",
        "sample_weight_": "sample_weighting/",
    }
    exact_groups = {
        "continuous_loss": "continuous_action/loss",
        "gate_aware_action_loss": "discrete_action/legacy_flow_enabled",
        "structured_temporal_action_loss": "discrete_action/structured_temporal_enabled",
        "mem_image_num_frames": "memory/image/num_frames",
        "mem_image_window_num_frames": "memory/image/window_num_frames",
        "state_num_frames": "memory/state/num_frames",
        "state_window_num_frames": "memory/state/window_num_frames",
        "action_history_num_frames": "memory/action/num_frames",
    }
    for key, value in policy_metrics.items():
        if key in {"loss", "loss_per_dim"}:
            continue
        if not isinstance(value, int | float):
            if isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    if isinstance(item, int | float):
                        grouped[f"policy_diagnostics/{key}/{index}"] = item
            continue
        if key in exact_groups:
            grouped[exact_groups[key]] = value
            continue
        matched = False
        for prefix, destination in prefix_groups.items():
            if key.startswith(prefix):
                destination_key = destination + key.removeprefix(prefix)
                # Semantic/domain train contributions are averaged by MetricsTracker over the
                # complete log window and across ranks. Do not replace them with the final batch.
                if destination_key not in grouped:
                    grouped[destination_key] = value
                matched = True
                break
        if not matched:
            grouped[f"policy_diagnostics/{key}"] = value

    per_dim = policy_metrics.get("loss_per_dim")
    if isinstance(per_dim, (list, tuple)) and action_names is not None:
        if len(per_dim) != len(action_names):
            raise ValueError(
                f"loss_per_dim has {len(per_dim)} values but the policy defines {len(action_names)} actions"
            )
        for name, value in zip(action_names, per_dim, strict=True):
            if isinstance(value, int | float):
                grouped[f"action_dimensions/train/{name}"] = value
    return grouped


def _is_eval_policy_metric(key: str, value: object) -> bool:
    return isinstance(value, int | float) and (
        key == "continuous_loss"
        or key.startswith(
            (
                "discrete_loss/",
                "discrete_accuracy/",
                "loss_contribution/",
                "loss_mean/",
                "loss_weight_fraction/",
                "loss_semantic_fraction/",
            )
        )
        or any(token in key for token in ("_pred_frac/", "_precision/", "_recall/"))
    )


def _record_train_loss_contributions(
    train_metrics: MetricsTracker, output_dict: dict[str, Any] | None
) -> None:
    """Route policy contributions, including slash-qualified semantic names, into meters."""
    if output_dict is None:
        return
    for output_key, value in output_dict.items():
        for prefix in ("loss_contribution/", "loss_mean/"):
            if not output_key.startswith(prefix):
                continue
            meter_key = f"{prefix.removesuffix('/')}/train/{output_key.removeprefix(prefix)}"
            if meter_key in train_metrics.metrics and isinstance(value, int | float):
                setattr(train_metrics, meter_key, float(value))
            break


def _wandb_eval_metrics(
    eval_loss: float,
    eval_batches: int,
    policy_metric_means: dict[str, float],
    action_dimension_means: dict[str, float] | None = None,
) -> dict[str, int | float]:
    grouped: dict[str, int | float] = {
        "overview/val_loss": eval_loss,
        "data/val_batches": eval_batches,
    }
    for key, mean in policy_metric_means.items():
        if key.startswith("discrete_loss/"):
            grouped[f"discrete_action/val_loss/{key.removeprefix('discrete_loss/')}"] = mean
        elif key.startswith("discrete_accuracy/"):
            grouped[f"discrete_action/val_accuracy/{key.removeprefix('discrete_accuracy/')}"] = mean
        elif any(token in key for token in ("_pred_frac/", "_precision/", "_recall/")):
            grouped[f"discrete_action/val_class_metrics/{key}"] = mean
        elif key == "continuous_loss":
            grouped["continuous_action/val_loss"] = mean
        elif key.startswith("loss_contribution/"):
            grouped[f"loss_contribution/val/{key.removeprefix('loss_contribution/')}"] = mean
        elif key.startswith("loss_mean/"):
            grouped[f"loss_mean/val/{key.removeprefix('loss_mean/')}"] = mean
        elif key.startswith("loss_weight_fraction/"):
            grouped[f"loss_weight_fraction/val/{key.removeprefix('loss_weight_fraction/')}"] = mean
        elif key.startswith("loss_semantic_fraction/"):
            grouped[f"loss_semantic_fraction/val/{key.removeprefix('loss_semantic_fraction/')}"] = mean
    for name, mean in (action_dimension_means or {}).items():
        grouped[f"action_dimensions/val/{name}"] = mean
    return grouped


def compute_policy_loss(policy, batch, *, sample_weights=None, weight_stats=None, **forward_kwargs):
    """Keep loss reduction identical for train and held-out batches."""
    if sample_weights is None:
        return policy.forward(batch, **forward_kwargs)
    per_sample_loss, output = policy.forward(batch, reduction="none", **forward_kwargs)
    loss = (per_sample_loss * sample_weights).sum() / (sample_weights.sum() + 1e-6)
    output = {} if output is None else output
    for key, value in (weight_stats or {}).items():
        output[f"sample_weight_{key}"] = value
    return loss, output


def update_policy(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    batch: Any,
    optimizer: Optimizer,
    grad_clip_norm: float,
    accelerator: "Accelerator",
    lr_scheduler=None,
    lock=None,
    sample_weighter=None,
    loss_scale: float = 1.0,
    optimizer_step: bool = True,
) -> tuple[MetricsTracker, dict | None]:
    """
    Performs a single training step to update the policy's weights.

    This function executes the forward and backward passes, clips gradients, and steps the optimizer and
    learning rate scheduler. Accelerator handles mixed-precision training automatically.

    Args:
        train_metrics: A MetricsTracker instance to record training statistics.
        policy: The policy model to be trained.
        batch: A batch of training data.
        optimizer: The optimizer used to update the policy's parameters.
        grad_clip_norm: The maximum norm for gradient clipping.
        accelerator: The Accelerator instance for distributed training and mixed precision.
        lr_scheduler: An optional learning rate scheduler.
        lock: An optional lock for thread-safe optimizer updates.
        sample_weighter: Optional SampleWeighter instance for per-sample loss weighting.

    Returns:
        A tuple containing:
        - The updated MetricsTracker with new statistics for this step.
        - A dictionary of outputs from the policy's forward pass, for logging purposes.
    """
    start_time = time.perf_counter()
    policy.train()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Compute sample weights if a weighter is provided
    sample_weights = None
    weight_stats = None
    if sample_weighter is not None:
        sample_weights, weight_stats = sample_weighter.compute_batch_weights(batch)

    sync_context = nullcontext() if optimizer_step else accelerator.no_sync(policy)
    with sync_context:
        record_training_stage("forward")
        # Let accelerator handle mixed precision
        with accelerator.autocast():
            loss, output_dict = compute_policy_loss(
                policy, batch, sample_weights=sample_weights, weight_stats=weight_stats
            )

            _record_train_loss_contributions(train_metrics, output_dict)

            # TODO(rcadene): policy.unnormalize_outputs(out_dict)

        # Use accelerator's backward method. Scale the loss so accumulated gradients
        # match the mean-gradient semantics of a single larger batch.
        record_training_stage("backward")
        accelerator.backward(loss / loss_scale)

    if optimizer_step:
        record_training_stage("optimizer")
        # Clip gradients if specified
        if grad_clip_norm > 0:
            grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                policy.parameters(), float("inf"), error_if_nonfinite=False
            )

        # Optimizer step
        with lock if lock is not None else nullcontext():
            optimizer.step()

        optimizer.zero_grad()

        # Step through pytorch scheduler at every optimizer update instead of every micro-batch
        if lr_scheduler is not None:
            lr_scheduler.step()

        # Update internal buffers if policy has update method
        if has_method(accelerator.unwrap_model(policy, keep_fp32_wrapper=True), "update"):
            accelerator.unwrap_model(policy, keep_fp32_wrapper=True).update()
        train_metrics.grad_norm = grad_norm.item()

    train_metrics.loss = loss.item()
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time
    if torch.cuda.is_available():
        train_metrics.gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
    return train_metrics, output_dict


def _resolve_task_variants_path(dataset_root: Path, configured_path: str | None) -> Path | None:
    if configured_path:
        path = Path(configured_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Task variants file does not exist: {path}")
        return path
    default_path = dataset_root / "meta" / "task_variants.json"
    return default_path if default_path.exists() else None


_STAGE_SEMANTICS = {
    "approach": "b2_approach",
    "handle_press": "handle_press",
    "traversal": "door_traversal",
}


def _validate_stage_task_variant_binding(dataset_root: Path, variants_path: Path) -> None:
    info_path = dataset_root / "meta" / "info.json"
    mixture_path = dataset_root / "meta" / "dataset_mixture.json"
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    mixture = json.loads(mixture_path.read_text()) if mixture_path.is_file() else None
    semantic_types = (
        [str(source.get("semantic_type", "")) for source in mixture.get("sources", [])]
        if mixture is not None
        else [str(info.get("semantic_type") or "")]
    )
    staged_semantics = [value for value in semantic_types if value in _STAGE_SEMANTICS]
    if not staged_semantics:
        return

    binding_path = dataset_root / "meta" / "task_variant_binding.json"
    if not binding_path.is_file():
        raise RuntimeError(
            f"Staged dataset is missing {binding_path}; refusing to train with task variants "
            "that may still be inherited from full episodes"
        )
    binding = json.loads(binding_path.read_text())
    variants_sha = hashlib.sha256(variants_path.read_bytes()).hexdigest()
    if binding.get("task_variants_sha256") != variants_sha:
        raise RuntimeError(
            "Staged dataset task variants do not match their hard binding: "
            f"variants={variants_path} binding={binding_path}"
        )

    if mixture is None:
        expected_stage = _STAGE_SEMANTICS[staged_semantics[0]]
        if binding.get("binding") != "stage_annotations" or binding.get("expected_stage") != expected_stage:
            raise RuntimeError(
                f"Invalid stage binding for semantic_type={staged_semantics[0]!r}: {binding_path}"
            )
    else:
        if binding.get("binding") != "stage_dataset_task_variants":
            raise RuntimeError(f"Staged mixture is not bound to staged source datasets: {binding_path}")
        expected_sources = [
            {
                "name": str(source["name"]),
                "semantic_type": str(source["semantic_type"]),
                "episode_range": list(source["episode_range"]),
            }
            for source in mixture["sources"]
        ]
        bound_sources = [
            {
                "name": str(source.get("name", "")),
                "semantic_type": str(source.get("semantic_type", "")),
                "episode_range": list(source.get("episode_range", [])),
            }
            for source in binding.get("sources", [])
        ]
        if bound_sources != expected_sources:
            raise RuntimeError(f"Staged mixture sources do not match their language binding: {binding_path}")


def load_task_variants(dataset_root: Path, configured_path: str | None) -> dict[int, list[str]]:
    """Load optional episode-level task rephrasings.

    Expected format:
        {
          "0": ["instruction A", "instruction B"],
          "1": ["instruction C", "instruction D"]
        }

    For convenience, values may also be {"tasks": [...]} or {"variants": [...]}.
    """
    path = _resolve_task_variants_path(dataset_root, configured_path)
    if path is None:
        return {}
    _validate_stage_task_variant_binding(dataset_root, path)

    raw = json.loads(path.read_text())
    if isinstance(raw, dict) and "episodes" in raw and isinstance(raw["episodes"], dict):
        raw = raw["episodes"]
    if not isinstance(raw, dict):
        raise ValueError(f"Task variants file must contain a JSON object: {path}")

    variants: dict[int, list[str]] = {}
    for ep_key, value in raw.items():
        if isinstance(value, str):
            candidates = [value]
        elif isinstance(value, dict):
            nested = value.get("tasks", value.get("variants"))
            candidates = nested if isinstance(nested, list) else []
        elif isinstance(value, list):
            candidates = value
        else:
            candidates = []
        candidates = [str(item).strip() for item in candidates if isinstance(item, str) and item.strip()]
        if candidates:
            variants[int(ep_key)] = candidates
    if not variants:
        raise ValueError(f"Task variants file contains no usable episode variants: {path}")

    logging.info("Loaded task variants from %s for %d episode(s)", path, len(variants))
    return variants


def _to_int_list(value: Any) -> list[int]:
    if isinstance(value, torch.Tensor):
        return [int(item) for item in value.detach().cpu().view(-1).tolist()]
    return [int(item) for item in value]


def _batch_tasks_as_list(task_value: Any, batch_size: int) -> list[str]:
    if isinstance(task_value, str):
        return [task_value] * batch_size
    if isinstance(task_value, (list, tuple)):
        return [str(item) for item in task_value]
    return [""] * batch_size


def _select_task_variant(
    candidates: list[str],
    *,
    seed: int,
    step: int,
    sample_index: int,
    episode_index: int,
    randomize: bool,
) -> str:
    if not randomize or len(candidates) == 1:
        return candidates[0]
    digest = hashlib.blake2b(
        f"{seed}:{step}:{sample_index}:{episode_index}".encode(),
        digest_size=8,
    ).digest()
    variant_index = int.from_bytes(digest, "big") % len(candidates)
    return candidates[variant_index]


def apply_task_variants_to_batch(
    batch: dict[str, Any],
    task_variants: dict[int, list[str]],
    *,
    step: int,
    seed: int | None,
    randomize: bool,
) -> int:
    if not task_variants or "episode_index" not in batch:
        return 0
    episode_indices = _to_int_list(batch["episode_index"])
    sample_indices = _to_int_list(batch["index"]) if "index" in batch else list(range(len(episode_indices)))
    tasks = _batch_tasks_as_list(batch.get("task"), len(episode_indices))

    applied = 0
    for i, episode_index in enumerate(episode_indices):
        candidates = task_variants.get(episode_index)
        if not candidates:
            continue
        tasks[i] = _select_task_variant(
            candidates,
            seed=seed if seed is not None else 0,
            step=step,
            sample_index=sample_indices[i],
            episode_index=episode_index,
            randomize=randomize,
        )
        applied += 1
    if applied:
        batch["task"] = tasks
    return applied


def build_episode_semantic_lookup(dataset, mixture_sources) -> tuple[torch.Tensor, tuple[str, ...]] | None:
    """Resolve arbitrary loss semantics from mixture metadata, never from language text."""
    if not mixture_sources:
        semantic_type = dataset.meta.info.semantic_type
        if not semantic_type:
            logging.warning("Dataset has no semantic_type metadata; semantic loss metrics disabled")
            return None
        return torch.zeros(dataset.meta.total_episodes, dtype=torch.long), (semantic_type,)
    semantic_names = tuple(dict.fromkeys(source.semantic_type for source in mixture_sources))
    semantic_to_id = {name: index for index, name in enumerate(semantic_names)}
    lookup = torch.full((dataset.meta.total_episodes,), -1, dtype=torch.long)
    for source in mixture_sources:
        lookup[source.episode_start : source.episode_stop] = semantic_to_id[source.semantic_type]
    if bool((lookup < 0).any()):
        logging.warning("Dataset semantic metadata does not cover every episode; metrics disabled")
        return None
    return lookup, semantic_names


def attach_loss_semantics(
    batch: dict[str, Any], episode_semantic_lookup: torch.Tensor | None, semantic_names: tuple[str, ...]
) -> None:
    if episode_semantic_lookup is None:
        return
    episode_indices = batch.get("episode_index")
    if not isinstance(episode_indices, torch.Tensor):
        raise ValueError("Semantic loss logging requires tensor episode_index values")
    lookup = episode_semantic_lookup.to(device=episode_indices.device)
    batch["loss_semantic_id"] = lookup[episode_indices.to(dtype=torch.long)]
    batch["loss_semantic_names"] = semantic_names


def attach_semantic_view_loss_semantics(batch: dict[str, Any], semantic_names: tuple[str, ...]) -> None:
    selected = batch.get("semantic_view_name")
    if not isinstance(selected, (list, tuple)):
        raise ValueError("semantic-view training batch lost semantic_view_name")
    name_to_id = {name: index for index, name in enumerate(semantic_names)}
    try:
        ids = [name_to_id[str(name)] for name in selected]
    except KeyError as exc:
        raise ValueError(f"unknown semantic view in batch: {exc.args[0]}") from exc
    batch["loss_semantic_id"] = torch.tensor(ids, dtype=torch.long)
    batch["loss_semantic_names"] = semantic_names


def prepare_semantic_sampling_catalog(catalog, dataset, cfg):
    """Index identical entry/temporal/static eligibility rules on disjoint splits."""
    if catalog is None:
        return None
    from dataclasses import replace
    if catalog.action_supervision and cfg.policy.type == 'pi05' and cfg.policy.z1_action_representation == 'ee_delta':
        catalog = replace(catalog, minimum_action_span=round(dataset.meta.fps/cfg.policy.control_frequency_hz))
    if cfg.dataset.semantic_state_instruction_matrix:
        catalog = with_stage_entry_lookback(
            catalog, dataset, phases=cfg.dataset.semantic_state_instruction_matrix
        )
    catalog = with_semantic_temporal_filter(catalog, dataset)
    if cfg.dataset.semantic_exclude_incomplete_static_starts:
        if not cfg.dataset.semantic_phases:
            raise ValueError("Incomplete static-start filtering requires dataset.semantic_phases")
        catalog = with_incomplete_static_start_filter(catalog, dataset)
    return catalog


def make_offline_sampler(cfg, dataset, semantic_views, relation_sampling, capped_train_to, *, is_main_process):
    """Shared train/validation sampling policy; split membership is the only difference."""
    active_cfg = cfg.trainable_config
    mixture_sources = None
    priority_frame_indices = None
    priority_fraction = 0.0
    interior_static_frame_indices = None
    terminal_static_frame_indices = None
    interior_static_weight = 1.0
    terminal_static_weight = 1.0
    if cfg.motion_balanced_sampling.enabled:
        if not isinstance(active_cfg, PI05Config):
            raise ValueError("Motion-balanced sampling currently requires a PI0.5 policy")
        from lerobot.policies.pi05.b2_action_transform import action_sample_offsets

        offsets = action_sample_offsets(
            active_cfg.chunk_size,
            float(dataset.meta.fps),
            float(active_cfg.control_frequency_hz or dataset.meta.fps),
        )
        motion_cfg = cfg.motion_balanced_sampling
        pool = None
        if is_main_process:
            pool = build_motion_priority_pool(
                dataset,
                ee_supervision_source=active_cfg.ee_supervision_source,
                horizon_frames=int(offsets[-1]),
                translation_threshold_m=motion_cfg.ee_translation_threshold_m,
                rotation_threshold_rad=motion_cfg.ee_rotation_threshold_rad,
                gripper_change_threshold=motion_cfg.gripper_change_threshold,
            )
        from accelerate.utils import broadcast_object_list

        pool = broadcast_object_list([pool])[0]
        if pool is None:
            raise RuntimeError("Failed to broadcast the motion-priority pool")
        priority_frame_indices = pool.frame_indices
        priority_fraction = motion_cfg.priority_fraction
        if is_main_process:
            logging.info(
                "Motion priority pool: %d/%d starts (%.2f%%); translation=%d, rotation=%d, "
                "gripper=%d; epoch mixture=%.1f%% priority",
                len(pool.frame_indices),
                pool.total_frames,
                100.0 * len(pool.frame_indices) / pool.total_frames,
                pool.translation_frames,
                pool.rotation_frames,
                pool.gripper_frames,
                100.0 * priority_fraction,
            )
    if cfg.static_horizon_sampling.enabled and relation_sampling is None:
        if not isinstance(active_cfg, PI05Config):
            raise ValueError("Static-horizon sampling currently requires a PI0.5 policy")
        from lerobot.policies.pi05.b2_action_transform import action_sample_offsets

        offsets = action_sample_offsets(
            active_cfg.chunk_size,
            float(dataset.meta.fps),
            float(active_cfg.control_frequency_hz or dataset.meta.fps),
        )
        static_cfg = cfg.static_horizon_sampling
        static_pool = None
        if is_main_process:
            static_pool = build_static_horizon_pool(
                dataset,
                horizon_frames=int(offsets[-1]) + 1,
                b2_tolerance=static_cfg.b2_tolerance,
                gripper_tolerance=static_cfg.gripper_tolerance,
            )
        from accelerate.utils import broadcast_object_list

        static_pool = broadcast_object_list([static_pool])[0]
        if static_pool is None:
            raise RuntimeError("Failed to broadcast the static-horizon pools")
        interior_static_frame_indices = static_pool.interior_frame_indices
        terminal_static_frame_indices = static_pool.terminal_frame_indices
        interior_static_weight = static_cfg.interior_weight
        terminal_static_weight = static_cfg.terminal_weight
        if is_main_process:
            logging.info(
                "Static-horizon sampling: interior=%d/%d weight=%.3f; terminal=%d/%d weight=%.3f",
                len(static_pool.interior_frame_indices),
                static_pool.total_frames,
                interior_static_weight,
                len(static_pool.terminal_frame_indices),
                static_pool.total_frames,
                terminal_static_weight,
            )
    # All non-streaming (map-style) datasets use EpisodeAwareSampler.
    # The order is a pure function of (seed, epoch), so every rank independently produces the
    # same permutation. accelerate then shards it disjointly across ranks via BatchSamplerShard
    # without needing a `generator` attribute to synchronize an RNG, and resume is sample-exact.
    semantic_eligible_frames = None
    semantic_frame_groups = None
    semantic_group_weights = None
    if semantic_views is not None and cfg.dataset.semantic_phases:
        if cfg.dataset_mixture_sampling.enabled:
            raise ValueError(
                "semantic phase sampling supersedes dataset-mixture sampling; encode physical "
                "source_group in semantic segments and use dataset.semantic_source_weights"
            )
        if relation_sampling is not None:
            semantic_eligible_frames = relation_sampling.eligible_frames
            semantic_frame_groups = relation_sampling.frame_groups
            semantic_group_weights = relation_sampling.group_weights
            semantic_group_names = relation_sampling.names
        else:
            (
                semantic_eligible_frames,
                semantic_frame_groups,
                semantic_group_weights,
                semantic_group_names,
            ) = semantic_phase_sampling_groups(
                semantic_views,
                list(dataset.meta.episodes["dataset_from_index"]),
                list(dataset.episodes or range(dataset.meta.total_episodes)),
                phases=cfg.dataset.semantic_phases,
                phase_weights=cfg.dataset.semantic_phase_weights,
                source_weights=cfg.dataset.semantic_source_weights,
                state_instruction_matrix=cfg.dataset.semantic_state_instruction_matrix,
                view_kind_weights=cfg.dataset.semantic_view_kind_weights,
            )
        if is_main_process:
            logging.info(
                "Semantic phase sampling: frames=%d groups=%s",
                len(semantic_eligible_frames),
                ", ".join(
                    f"{name}={weight:.1%}"
                    for name, weight in zip(semantic_group_names, semantic_group_weights, strict=True)
                ),
            )
    if semantic_eligible_frames is None and dataset.reader.action_supervision:
        # The ordinary sampler also supports intervention-only datasets without
        # semantic balancing. Never sample model anchors and mask them later.
        semantic_eligible_frames = []
        for episode in dataset.episodes or range(dataset.meta.total_episodes):
            start = int(dataset.meta.episodes[episode]['dataset_from_index'])
            stop = int(dataset.meta.episodes[episode]['dataset_to_index'])
            scope = dataset.reader.action_supervision.get(episode)
            ranges = ((0, stop-start),) if scope is None else scope.ranges
            minimum_span = (round(dataset.meta.fps / active_cfg.control_frequency_hz)
                if scope is not None and active_cfg.type == 'pi05' and active_cfg.z1_action_representation == 'ee_delta' else 0)
            semantic_eligible_frames.extend(start+frame for left,right in ranges for frame in range(left,right-minimum_span))
    if cfg.dataset_mixture_sampling.enabled:
        mixture_sources = load_dataset_mixture_manifest(
            cfg.dataset_mixture_sampling.manifest_path,
            # The manifest is defined in the aggregate dataset's global episode-index
            # space.  ``dataset.num_episodes`` only counts the post-split training subset;
            # the sampler below intersects each global source range with that subset.
            num_episodes=dataset.meta.total_episodes,
        )
        if is_main_process:
            logging.info(
                "Dataset mixture sampling: %s",
                ", ".join(f"{source.name}={source.weight:.1%}" for source in mixture_sources),
            )
    sampler = EpisodeAwareSampler(
        dataset.meta.episodes["dataset_from_index"],
        capped_train_to or dataset.meta.episodes["dataset_to_index"],
        episode_indices_to_use=dataset.episodes,
        drop_n_last_frames=getattr(active_cfg, "drop_n_last_frames", 0),
        shuffle=True,
        seed=cfg.seed if cfg.seed is not None else 0,
        absolute_to_relative_idx=dataset.absolute_to_relative_idx,
        priority_frame_indices=priority_frame_indices,
        priority_fraction=priority_fraction,
        interior_static_frame_indices=interior_static_frame_indices,
        terminal_static_frame_indices=terminal_static_frame_indices,
        interior_static_weight=interior_static_weight,
        terminal_static_weight=terminal_static_weight,
        source_episode_indices=(
            [source.episode_indices for source in mixture_sources] if mixture_sources else None
        ),
        source_weights=([source.weight for source in mixture_sources] if mixture_sources else None),
        eligible_frame_indices=semantic_eligible_frames,
        sampling_group_frame_indices=semantic_frame_groups,
        sampling_group_weights=semantic_group_weights,
        sampling_group_labels=None if relation_sampling is None else relation_sampling.intents,
        sampling_group_states=None if relation_sampling is None else relation_sampling.states,
        sampling_group_frame_weights=None
        if relation_sampling is None
        else relation_sampling.frame_weights,
    )
    return sampler, mixture_sources


def make_semantic_relation_sampling(cfg, dataset, semantic_views, *, is_main_process):
    """Build the same state/instruction/domain/static-weight plan for either split."""
    relation_sampling = None
    if semantic_views is not None and cfg.dataset.semantic_state_instruction_matrix:
        static_args = {}
        if cfg.static_horizon_sampling.enabled:
            from accelerate.utils import broadcast_object_list

            from lerobot.policies.pi05.b2_action_transform import action_sample_offsets

            offsets = action_sample_offsets(
                cfg.trainable_config.chunk_size,
                float(dataset.meta.fps),
                float(cfg.trainable_config.control_frequency_hz or dataset.meta.fps),
            )
            pool = (
                build_static_horizon_pool(
                    dataset,
                    horizon_frames=int(offsets[-1]) + 1,
                    b2_tolerance=cfg.static_horizon_sampling.b2_tolerance,
                    gripper_tolerance=cfg.static_horizon_sampling.gripper_tolerance,
                )
                if is_main_process
                else None
            )
            pool = broadcast_object_list([pool])[0]
            static_args = {
                "interior_static_frames": pool.interior_frame_indices,
                "terminal_static_frames": pool.terminal_frame_indices,
                "interior_static_weight": cfg.static_horizon_sampling.interior_weight,
                "terminal_static_weight": cfg.static_horizon_sampling.terminal_weight,
            }
        relation_sampling = semantic_relation_sampling_groups(
            semantic_views,
            list(dataset.meta.episodes["dataset_from_index"]),
            list(dataset.episodes or range(dataset.meta.total_episodes)),
            state_instruction_matrix=cfg.dataset.semantic_state_instruction_matrix,
            phase_weights=cfg.dataset.semantic_phase_weights,
            source_weights=cfg.dataset.semantic_source_weights,
            **static_args,
            domain_weights=cfg.dataset.semantic_domain_weights,
            instruction_domain_weights=cfg.dataset.semantic_instruction_domain_weights,
        )
    return relation_sampling


def validate_loss_sampling_groups(train_plan, eval_plan):
    """An automatic availability policy must not silently change the eval target."""
    if train_plan is None and eval_plan is None:
        return
    if train_plan is None or eval_plan is None:
        raise ValueError("Training and validation require the same semantic sampling strategy")
    expected = dict(zip(train_plan.names, train_plan.group_weights, strict=True))
    actual = dict(zip(eval_plan.names, eval_plan.group_weights, strict=True))
    if expected.keys() != actual.keys() or any(
        not np.isclose(weight, actual[name], rtol=1e-12, atol=1e-12)
        for name, weight in expected.items()
    ):
        raise ValueError(
            "Held-out recordings cannot represent the training sampling groups/weights; "
            "add held-out coverage rather than changing recording-hash assignments. "
            f"train={expected}, validation={actual}"
        )


def select_balanced_eval_indices(
    task_indices: np.ndarray,
    max_samples: int,
    *,
    eligible_indices: list[int] | None = None,
    source_indices: np.ndarray | None = None,
    source_weights: dict[int, float] | None = None,
) -> list[int]:
    """Select time-spread validation frames from every task/source group."""
    candidates = (
        np.asarray(eligible_indices, dtype=np.int64)
        if eligible_indices is not None
        else np.arange(len(task_indices), dtype=np.int64)
    )
    if source_indices is not None and source_indices.shape != task_indices.shape:
        raise ValueError("source_indices and task_indices must have the same shape")
    group_keys = [
        (int(source_indices[index]), int(task_indices[index]))
        if source_indices is not None
        else (int(task_indices[index]),)
        for index in candidates
    ]
    unique_keys = sorted(set(group_keys))
    if not unique_keys or max_samples <= 0:
        return []
    if source_weights is None:
        normalized_weights = np.full(len(unique_keys), 1.0 / len(unique_keys))
    else:
        groups_per_source: dict[int, int] = {}
        for key in unique_keys:
            groups_per_source[key[0]] = groups_per_source.get(key[0], 0) + 1
        raw_weights = np.asarray(
            [source_weights[key[0]] / groups_per_source[key[0]] for key in unique_keys],
            dtype=np.float64,
        )
        normalized_weights = raw_weights / raw_weights.sum()
    exact_quotas = normalized_weights * max_samples
    quotas = np.floor(exact_quotas).astype(np.int64)
    remainder_order = np.argsort(-(exact_quotas - quotas), kind="stable")
    quotas[remainder_order[: max_samples - int(quotas.sum())]] += 1
    selected: list[int] = []
    key_array = np.asarray(group_keys, dtype=np.int64)
    for key, quota in zip(unique_keys, quotas.tolist(), strict=True):
        if quota == 0:
            continue
        mask = np.all(key_array == np.asarray(key, dtype=np.int64), axis=1)
        group_candidates = candidates[mask]
        if len(group_candidates) <= quota:
            selected.extend(group_candidates.tolist())
            continue
        positions = np.linspace(0, len(group_candidates) - 1, num=quota, dtype=np.int64)
        selected.extend(group_candidates[positions].tolist())
    return selected


def resolve_task_complete_sampling(dataset, policy_cfg) -> tuple[list[int], dict[int, int]] | None:
    """Cap post-completion chunk starts while retaining the full episode as label context."""
    from lerobot.policies.pi05.b2_action_transform import DATASET_ACTION_NAMES, TASK_COMPLETE_NAME

    if policy_cfg.type != "pi05" or not policy_cfg.action_predict_task_complete:
        return None
    action_names = dataset.meta.features.get(ACTION, {}).get("names") or []
    if tuple(action_names[: len(DATASET_ACTION_NAMES)]) != DATASET_ACTION_NAMES:
        return None
    tail_seconds = policy_cfg.task_complete_sample_tail_seconds
    tail_frames = None if tail_seconds is None else int(np.ceil(float(tail_seconds) * dataset.meta.fps))
    selected_episodes = set(dataset.episodes or range(dataset.num_episodes))
    first_complete: dict[int, int] = {}
    seen_incomplete_after_complete: set[int] = set()
    dim = action_names.index(TASK_COMPLETE_NAME)
    columns = dataset.hf_dataset.select_columns([ACTION, "episode_index", "frame_index"]).with_format("numpy")
    for batch in columns.iter(batch_size=65_536):
        actions = np.asarray(batch[ACTION])
        episode_indices = np.asarray(batch["episode_index"], dtype=np.int64)
        frame_indices = np.asarray(batch["frame_index"], dtype=np.int64)
        complete = actions[:, dim] > 0
        for episode_index, frame_index, is_complete in zip(
            episode_indices, frame_indices, complete, strict=True
        ):
            episode_index = int(episode_index)
            if episode_index not in selected_episodes:
                continue
            if is_complete:
                first_complete.setdefault(episode_index, int(frame_index))
            elif episode_index in first_complete:
                seen_incomplete_after_complete.add(episode_index)
    if seen_incomplete_after_complete:
        raise ValueError(
            "task_complete must be monotonic within every episode; false follows true in episodes "
            f"{sorted(seen_incomplete_after_complete)[:10]}"
        )
    missing = sorted(selected_episodes - first_complete.keys())
    missing_set = set(missing)
    if missing:
        logging.warning(
            "Skipping %d selected episode(s) without an explicit task_complete tail: %s",
            len(missing),
            missing[:10],
        )

    from_indices = [int(value) for value in dataset.meta.episodes["dataset_from_index"]]
    original_to = [int(value) for value in dataset.meta.episodes["dataset_to_index"]]
    capped_to = list(original_to)
    start_counts: dict[int, int] = {}
    for episode_index in selected_episodes:
        if episode_index in missing_set:
            start_counts[episode_index] = 0
            capped_to[episode_index] = from_indices[episode_index]
            continue
        episode_length = original_to[episode_index] - from_indices[episode_index]
        count = (
            episode_length
            if tail_frames is None
            else min(episode_length, first_complete[episode_index] + 1 + tail_frames)
        )
        start_counts[episode_index] = count
        capped_to[episode_index] = from_indices[episode_index] + count
    return capped_to, start_counts


def configure_action_bool_balance(
    cfg: TrainPipelineConfig,
    dataset,
    start_counts: dict[int, int] | None = None,
    *,
    exclude_task_status: bool = False,
    semantic_views=None,
    semantic_phases: list[str] | None = None,
    semantic_view_kind_weights: dict[str, float] | None = None,
    semantic_state_instruction_matrix: dict[str, dict[str, dict[str, str]]] | None = None,
    relation_sampling=None,
) -> dict[str, dict[str, int | float]] | None:
    """Resolve fixed class priors for every enabled boolean action from the train split."""
    policy_cfg = cfg.trainable_config
    if policy_cfg.type != "pi05":
        return None
    action_names = dataset.meta.features.get(ACTION, {}).get("names") or []
    from lerobot.policies.pi05.b2_action_transform import DATASET_ACTION_NAMES

    if tuple(action_names[: len(DATASET_ACTION_NAMES)]) != DATASET_ACTION_NAMES:
        return None

    enabled = {
        "arm_teleop_inactive": policy_cfg.action_predict_arm_teleop_inactive,
        "arm_reset": policy_cfg.action_predict_arm_reset,
        "gripper_target": policy_cfg.action_predict_gripper
        and policy_cfg.gripper_target_representation == "binary_position",
        "task_complete": policy_cfg.action_predict_task_complete and not exclude_task_status,
    }
    enabled_names = [name for name, is_enabled in enabled.items() if is_enabled]
    if not enabled_names:
        return None

    # Keep the generic training entry point free of eager PI0.5 imports.
    from lerobot.policies.pi05.b2_action_transform import (
        action_label_multiplicity,
        action_sample_offsets,
    )

    episode_indices = dataset.episodes if dataset.episodes is not None else list(range(dataset.num_episodes))
    episodes_meta = dataset.meta.episodes
    lengths = [
        int(episodes_meta[episode_index]["dataset_to_index"])
        - int(episodes_meta[episode_index]["dataset_from_index"])
        for episode_index in episode_indices
    ]
    control_frequency_hz = float(policy_cfg.control_frequency_hz or dataset.meta.fps)
    offsets = action_sample_offsets(
        policy_cfg.chunk_size,
        float(dataset.meta.fps),
        control_frequency_hz,
    )
    semantic_complete_mass: dict[int, np.ndarray] = {}
    semantic_hold_mass: dict[int, np.ndarray] = {}
    use_phase_multiplicity = semantic_views is not None and bool(semantic_phases)
    if use_phase_multiplicity:
        if not semantic_state_instruction_matrix:
            positive_view_kinds = {
                name for name, weight in (semantic_view_kind_weights or {}).items() if weight > 0
            }
            if positive_view_kinds != {"primary"}:
                raise ValueError(
                    "Exact arm-mode balancing for legacy semantic phase sampling requires "
                    "semantic_view_kind_weights to enable only the primary view"
                )
        episode_multiplicities = {}
        for episode_index, length in zip(episode_indices, lengths, strict=True):
            multiplicity = np.zeros(length, dtype=np.float64)
            complete_mass = np.zeros(length, dtype=np.float64)
            hold_mass = np.zeros(length, dtype=np.float64)
            for segment in semantic_views.segments.get(episode_index, ()):
                if segment.phase not in semantic_phases:
                    continue
                matching_views = [
                    view
                    for view in semantic_views.episodes.get(episode_index, ())
                    if (view.frame_start is None or view.frame_start < segment.frame_stop)
                    and (view.frame_stop is None or view.frame_stop > segment.frame_start)
                    and (
                        semantic_view_matches_relation(
                            view,
                            segment,
                            semantic_state_instruction_matrix,
                        )
                        if semantic_state_instruction_matrix
                        else view.view_kind == "primary"
                    )
                ]
                if not matching_views:
                    continue
                weights = np.asarray([view.weight for view in matching_views], dtype=np.float64)
                if np.any(weights < 0) or float(weights.sum()) <= 0:
                    raise ValueError(
                        "Configured semantic views must have nonnegative weights with positive total: "
                        f"episode={episode_index}, phase={segment.phase}"
                    )
                weights /= weights.sum()
                starts = np.arange(segment.frame_start, segment.frame_stop, dtype=np.int64)
                probabilities = np.repeat(weights[:, None], len(starts), axis=1)
                probabilities *= np.asarray(
                    [
                        [
                            (view.frame_start is None or view.frame_start <= frame < view.frame_stop)
                            and semantic_view_start_allowed(semantic_views, view, episode_index, int(frame))
                            for frame in starts
                        ]
                        for view in matching_views
                    ]
                )
                mass = probabilities.sum(axis=0)
                keep = mass > 0
                starts = starts[keep]
                probabilities = probabilities[:, keep] / mass[keep]
                if relation_sampling is not None:
                    absolute_starts = starts + int(episodes_meta[episode_index]["dataset_from_index"])
                    probabilities = np.asarray(
                        [
                            semantic_pair_probabilities(
                                relation_sampling, segment.phase, view.canonical_intent, absolute_starts
                            )
                            * (
                                np.ones(len(starts), dtype=bool)
                                if view.frame_start is None
                                else ((starts >= view.frame_start) & (starts < view.frame_stop))
                            )
                            for view in matching_views
                        ]
                    ) * len(relation_sampling.eligible_frames)
                for offset in offsets:
                    offset = int(offset)
                    if offset < 0:
                        raise ValueError("Action sample offsets must be nonnegative")
                    virtual_targets = starts + offset
                    # Temporal dataset padding repeats the final physical action.  Semantic
                    # completion then turns the padded suffix into an explicit hold, so every
                    # action slot remains part of the boolean prior just as it is in the batch.
                    target_indices = np.minimum(virtual_targets, length - 1)
                    np.add.at(multiplicity, target_indices, probabilities.sum(axis=0))
                    for view, probability in zip(matching_views, probabilities, strict=True):
                        completed = np.full(len(virtual_targets), view.status == "complete")
                        if view.status != "complete" and view.completion_frame is not None:
                            completed = virtual_targets >= view.completion_frame
                        held = completed | (view.action_supervision == "hold")
                        np.add.at(complete_mass, target_indices, probability * completed)
                        np.add.at(hold_mass, target_indices, probability * held)
            episode_multiplicities[episode_index] = multiplicity
            semantic_complete_mass[episode_index] = complete_mass
            semantic_hold_mass[episode_index] = hold_mass
    else:
        episode_multiplicities = {
            episode_index: action_label_multiplicity(
                length,
                offsets,
                num_start_frames=None if start_counts is None else start_counts[episode_index],
            ).numpy()
            for episode_index, length in zip(episode_indices, lengths, strict=True)
        }
    counts: dict[str, list[float]] = {name: [0.0, 0.0] for name in enabled_names}
    if counts:
        missing_names = [name for name in counts if name not in action_names]
        if missing_names:
            raise ValueError(f"Enabled boolean actions are absent from the dataset: {missing_names}")
        action_indices = {name: action_names.index(name) for name in counts}
        columns = dataset.hf_dataset.select_columns([ACTION, "episode_index", "frame_index"]).with_format(
            "numpy"
        )
        for batch in columns.iter(batch_size=65_536):
            actions = np.asarray(batch[ACTION])
            batch_episode_indices = np.asarray(batch["episode_index"], dtype=np.int64)
            frame_indices = np.asarray(batch["frame_index"], dtype=np.int64)
            if {"arm_teleop_inactive", "arm_reset"}.issubset(action_indices):
                inactive = actions[:, action_indices["arm_teleop_inactive"]] > 0
                reset = actions[:, action_indices["arm_reset"]] > 0
                invalid = np.flatnonzero(inactive & reset)
                if len(invalid):
                    row = int(invalid[0])
                    raise ValueError(
                        "Invalid arm mode label: arm_teleop_inactive and arm_reset are both true at "
                        f"episode={int(batch_episode_indices[row])}, frame={int(frame_indices[row])}"
                    )
            label_multiplicity = np.fromiter(
                (
                    episode_multiplicities[int(episode_index)][int(frame_index)]
                    for episode_index, frame_index in zip(batch_episode_indices, frame_indices, strict=True)
                ),
                dtype=np.float64,
                count=len(frame_indices),
            )
            for name, dim in action_indices.items():
                if name == "gripper_target" and policy_cfg.action_gripper_target_true_side == "negative":
                    target_true = actions[:, dim] < 0
                else:
                    target_true = actions[:, dim] > 0
                if use_phase_multiplicity and name in {
                    "task_complete",
                    "arm_teleop_inactive",
                    "arm_reset",
                }:
                    completed = np.fromiter(
                        (
                            semantic_complete_mass[int(episode_index)][int(frame_index)]
                            for episode_index, frame_index in zip(
                                batch_episode_indices, frame_indices, strict=True
                            )
                        ),
                        dtype=np.float64,
                        count=len(frame_indices),
                    )
                    held = np.fromiter(
                        (
                            semantic_hold_mass[int(episode_index)][int(frame_index)]
                            for episode_index, frame_index in zip(
                                batch_episode_indices, frame_indices, strict=True
                            )
                        ),
                        dtype=np.float64,
                        count=len(frame_indices),
                    )
                    if name == "task_complete":
                        positive = float(completed.sum())
                    elif name == "arm_teleop_inactive":
                        positive = float((held + (label_multiplicity - held) * target_true).sum())
                    else:
                        positive = float(((label_multiplicity - held) * target_true).sum())
                    total = float(label_multiplicity.sum())
                    counts[name][0] += positive
                    counts[name][1] += total - positive
                    continue
                positive = float(label_multiplicity[target_true].sum())
                counts[name][0] += positive
                counts[name][1] += float(label_multiplicity.sum()) - positive

    stats: dict[str, dict[str, int | float]] = {}
    true_fractions: dict[str, float] = {}
    bool_weight = float(policy_cfg.action_bool_loss_weight)
    for name, (positive, negative) in counts.items():
        known = positive + negative
        true_fraction = positive / known
        true_fractions[name] = true_fraction
        has_both_classes = positive > 0 and negative > 0
        stats[name] = {
            "positive_labels": positive,
            "negative_labels": negative,
            "known_labels": known,
            "true_fraction": true_fraction,
            "has_both_classes": has_both_classes,
            "true_weight": bool_weight * 0.5 / true_fraction if has_both_classes else bool_weight,
            "false_weight": bool_weight * 0.5 / (1.0 - true_fraction) if has_both_classes else bool_weight,
        }

    saved_fractions = dict(policy_cfg.action_bool_true_fractions)
    if (
        not exclude_task_status
        and cfg.resume
        and not cfg.resume_with_updated_dataset
        and saved_fractions
        and saved_fractions != true_fractions
    ):
        raise ValueError(
            "Resume train-split boolean priors disagree with the checkpoint: "
            f"checkpoint={saved_fractions}, current={true_fractions}"
        )
    if (
        not exclude_task_status
        and cfg.resume
        and cfg.resume_with_updated_dataset
        and saved_fractions != true_fractions
    ):
        logging.warning(
            "Resuming with an explicitly updated dataset: replacing checkpoint boolean priors "
            "(%s) with freshly measured train-split priors (%s)",
            saved_fractions,
            true_fractions,
        )
    policy_cfg.action_bool_true_fractions = true_fractions
    return stats


@parser.wrap()
def train(cfg: TrainPipelineConfig, accelerator: "Accelerator | None" = None):
    """
    Main function to train a policy.

    This function orchestrates the entire training pipeline, including:
    - Setting up logging, seeding, and device configuration.
    - Creating the dataset, evaluation environment (if applicable), policy, and optimizer.
    - Handling resumption from a checkpoint.
    - Running the main training loop, which involves fetching data batches and calling `update_policy`.
    - Periodically logging metrics, saving model checkpoints, and evaluating the policy.
    - Pushing the final trained model to the Hugging Face Hub if configured.

    Args:
        cfg: A `TrainPipelineConfig` object containing all training configurations.
        accelerator: Optional Accelerator instance. If None, one will be created automatically.
    """
    if cfg.job.is_remote:
        return submit_to_hf(cfg)

    from lerobot.utils.import_utils import require_package

    require_package("accelerate", extra="training")
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, DistributedType, InitProcessGroupKwargs

    cfg.validate()

    semantic_views = (
        load_semantic_views(cfg.dataset.semantic_views_path, task_namespaces=cfg.dataset.semantic_task_namespaces,
                            task_source_groups=cfg.dataset.semantic_task_source_groups)
        if cfg.dataset.semantic_views_path is not None
        else None
    )
    if semantic_views is not None:
        if cfg.dataset.task_variants_path is not None:
            raise ValueError("semantic_views_path supersedes task_variants_path; configure only one")
        if semantic_views.selected_episodes is not None:
            requested = None if cfg.dataset.episodes is None else set(cfg.dataset.episodes)
            selected = set(semantic_views.selected_episodes)
            if requested is None:
                cfg.dataset.episodes = list(semantic_views.selected_episodes)
            elif not requested.issubset(selected):
                raise ValueError(
                    "dataset.episodes contains episodes excluded by the semantic-view sidecar: "
                    f"{sorted(requested - selected)[:10]}"
                )
        if cfg.trainable_config.type != "pi05":
            raise ValueError("semantic views currently require PI0.5")
        saved_manifest_hash = cfg.trainable_config.semantic_view_manifest_sha256
        if (
            cfg.resume
            and saved_manifest_hash != semantic_views.sha256
            and not cfg.resume_with_updated_dataset
        ):
            raise ValueError(
                "Resume semantic-view provenance differs from the checkpoint; pass "
                "resume_with_updated_dataset=true and fork a new run to use the new sidecar"
            )
        cfg.trainable_config.semantic_view_manifest_sha256 = semantic_views.sha256
        cfg.trainable_config.semantic_view_manifest_version = 1
        cfg.trainable_config.semantic_state_instruction_matrix = dict(
            cfg.dataset.semantic_state_instruction_matrix
        )
        cfg.trainable_config.semantic_view_kind_weights = dict(cfg.dataset.semantic_view_kind_weights)
        if (
            cfg.dataset.semantic_domain_weights is None and cfg.dataset.semantic_state_instruction_matrix
        ) or cfg.dataset.semantic_domain_weights:
            from lerobot.data_domains import select_domain_episodes

            cfg.dataset.episodes = select_domain_episodes(
                semantic_views,
                cfg.dataset.episodes if cfg.dataset.episodes is not None else sorted(semantic_views.episodes),
                cfg.dataset.semantic_domain_weights,
            )

    if isinstance(cfg.policy, PI05Config) and (
        cfg.policy.mem_vit_enabled
        and cfg.policy.mem_vit_finetune_mode == "lora"
        and not cfg.policy.freeze_vision_encoder
        and cfg.peft is None
        and not cfg.policy.use_peft
    ):
        raise ValueError("mem_vit_finetune_mode=lora requires PEFT (--peft.method_type=LORA).")

    # Create Accelerator if not provided
    # It will automatically detect if running in distributed mode or single-process mode
    # We set step_scheduler_with_optimizer=False to prevent accelerate from adjusting the lr_scheduler steps based on the num_processes
    # We set find_unused_parameters=True to handle models with conditional computation
    if accelerator is None:
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        # Long CPU-only statistics use a separate Gloo group below; this remains
        # the timeout for actual training collectives.
        process_group_kwargs = InitProcessGroupKwargs(timeout=timedelta(hours=2))
        # Accelerate auto-detects the device based on the available hardware and ignores the policy.device setting.
        # Force the device to be CPU when the active config's device is set to CPU (works for both policy and reward model training).
        force_cpu = cfg.trainable_config.device == "cpu"
        # Drive Accelerate's autocast from policy.dtype (bf16/fp16 activate it; float32/absent -> launcher default).
        policy_dtype = getattr(cfg.trainable_config, "dtype", None)
        mixed_precision = {"bfloat16": "bf16", "float16": "fp16", "float32": "no"}.get(policy_dtype)
        accelerator = Accelerator(
            step_scheduler_with_optimizer=False,
            mixed_precision=mixed_precision,
            kwargs_handlers=[ddp_kwargs, process_group_kwargs],
            cpu=force_cpu,
        )

    init_logging(accelerator=accelerator)

    # Determine if this is the main process (for logging and checkpointing)
    # When using accelerate, only the main process should log to avoid duplicate outputs
    is_main_process = accelerator.is_main_process

    # Only log on main process
    if is_main_process:
        logging.info(pformat(cfg.to_dict()))

    # Initialize wandb only on main process
    if cfg.wandb.enable and cfg.wandb.project and is_main_process:
        wandb_logger = WandBLogger(cfg)
    else:
        wandb_logger = None
        if is_main_process:
            logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    if cfg.seed is not None:
        set_seed(cfg.seed, accelerator=accelerator)

    # Use accelerator's device
    device = accelerator.device
    if device.type == "cuda":
        device = torch.device("cuda", accelerator.local_process_index)
        torch.cuda.set_device(device)
    cfg.trainable_config.device = str(device)
    if cfg.cudnn_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # Dataset loading synchronization: the global main process downloads once to the shared
    # dataset root, then a barrier lets every other rank read the already-populated copy.
    # LeRobotDataset skips its snapshot_download when try_load() succeeds, so no rank re-downloads.
    if is_main_process:
        logging.info("Creating dataset")
        dataset, eval_dataset = make_train_eval_datasets(cfg)

    accelerator.wait_for_everyone()

    flight_recorder = TrainingFlightRecorder(cfg.output_dir, accelerator.process_index)

    # Other ranks read from the shared copy populated by the main process.
    if not is_main_process:
        dataset, eval_dataset = make_train_eval_datasets(cfg)

    from lerobot.datasets.reset_presets import ResetPresetCatalog
    from lerobot.policies.pi05.action_history import RESET_TARGET_NAMES
    from lerobot.utils.reset_presets import PRESET_SIDECAR

    reset_presets = None
    history_reset_targets = (isinstance(cfg.policy, PI05Config) and cfg.policy.action_history_enabled
                             and bool(set(cfg.policy.action_history_feature_names) & set(RESET_TARGET_NAMES)))
    if isinstance(cfg.policy, PI05Config) and (cfg.policy.action_predict_reset_preset or history_reset_targets):
        reset_path = cfg.reset_preset_sidecar or dataset.root / "meta" / PRESET_SIDECAR
        reset_presets = ResetPresetCatalog(
            reset_path, cfg.policy.reset_preset_catalog, dataset_root=dataset.root,
            unknown_target_policy=cfg.reset_preset_unknown_target_policy,
        )
        saved_sha = cfg.policy.reset_preset_manifest_sha256
        if cfg.resume and saved_sha != reset_presets.sha256 and not cfg.resume_with_updated_dataset:
            raise ValueError(
                "Reset preset supervision changed on resume; use the explicit dataset-update workflow"
            )
        cfg.policy.reset_preset_manifest_sha256 = reset_presets.sha256
        if is_main_process:
            cfg.output_dir.mkdir(parents=True, exist_ok=True)
            (cfg.output_dir / PRESET_SIDECAR).write_bytes(reset_presets.payload)
            logging.info("Reset preset unknown target policy: %s; audited unresolved spans: %s",
                         cfg.reset_preset_unknown_target_policy, reset_presets.unresolved)

    dataset_split_manifest = None
    if cfg.dataset.eval_split > 0:
        base_episodes = (
            list(cfg.dataset.episodes)
            if cfg.dataset.episodes is not None
            else list(range(dataset.meta.total_episodes))
        )
        dataset_split_manifest = split_manifest(
            load_recording_ids(dataset.root, base_episodes, semantic_views), cfg.dataset.eval_split
        )
        if cfg.resume:
            saved_path = cfg.checkpoint_path / PRETRAINED_MODEL_DIR / "dataset_split.json"
            saved_split = json.loads(saved_path.read_text()) if saved_path.is_file() else {}
            validate_resume_split(
                saved_split, dataset_split_manifest, updated_dataset=cfg.resume_with_updated_dataset
            )
        if is_main_process:
            cfg.output_dir.mkdir(parents=True, exist_ok=True)
            (cfg.output_dir / "dataset_split.json").write_text(
                json.dumps(dataset_split_manifest, indent=2) + "\n"
            )

    # Create environment used for evaluating checkpoints during training on simulation data.
    # On real-world data, no need to create an environment as evaluations are done outside train.py,
    # using the eval.py instead, with gym_dora environment and dora-rs.
    eval_env = None
    if cfg.env_eval_freq > 0 and cfg.env is not None and is_main_process:
        logging.info("Creating env")
        eval_env = make_env(cfg.env, n_envs=cfg.eval.batch_size, use_async_envs=cfg.eval.use_async_envs)

    task_variants = (
        {} if semantic_views is not None else load_task_variants(dataset.root, cfg.dataset.task_variants_path)
    )
    base_semantic_views = semantic_views
    semantic_views = prepare_semantic_sampling_catalog(base_semantic_views, dataset, cfg)
    eval_semantic_views = (
        prepare_semantic_sampling_catalog(base_semantic_views, eval_dataset, cfg)
        if eval_dataset is not None and cfg.eval_steps > 0 else None
    )
    relation_sampling = make_semantic_relation_sampling(
        cfg, dataset, semantic_views, is_main_process=is_main_process
    )
    if semantic_views is not None:
        expected_episodes = set(dataset.episodes or range(dataset.meta.total_episodes))
        missing = expected_episodes - set(semantic_views.episodes)
        if missing:
            raise ValueError(f"semantic-view sidecar is missing selected episodes: {sorted(missing)[:10]}")
        if is_main_process:
            cfg.output_dir.mkdir(parents=True, exist_ok=True)
            semantic_record = {
                "path": str(semantic_views.path),
                "sha256": semantic_views.sha256,
                "version": 1,
                "selected_episodes": sorted(expected_episodes),
                "view_kind_weights": cfg.dataset.semantic_view_kind_weights,
                "state_instruction_matrix": cfg.dataset.semantic_state_instruction_matrix,
                "phases": cfg.dataset.semantic_phases,
                "phase_weights": cfg.dataset.semantic_phase_weights,
                "task_namespaces": cfg.dataset.semantic_task_namespaces,
                "task_source_groups": cfg.dataset.semantic_task_source_groups,
                "task_probabilities": {
                    task: sum(weight for state, weight in zip(
                        relation_sampling.states, relation_sampling.group_weights, strict=True
                    ) if state.startswith(task + "::"))
                    for task in cfg.dataset.semantic_task_namespaces
                } if relation_sampling is not None else {},
                "source_weights": cfg.dataset.semantic_source_weights,
                "domain_weights": cfg.dataset.semantic_domain_weights,
                "domain_sampling_policy": "automatic_sim3_real1_available_per_cell"
                if cfg.dataset.semantic_domain_weights is None
                else "explicit",
                "instruction_domain_weights": cfg.dataset.semantic_instruction_domain_weights,
                "exclude_incomplete_static_starts": cfg.dataset.semantic_exclude_incomplete_static_starts,
                "stage_entry_lookback": {
                    "xy_distance_m": 0.5, "yaw_distance_deg": 30,
                    "starts": {f"{episode}/{phase}": start for (episode, phase), start
                               in semantic_views.stage_entry_starts.items()},
                },
                "sampling_strategy": "state_instruction_cells"
                if relation_sampling is not None
                else "physical_frames",
                "sampling_groups": []
                if relation_sampling is None
                else [
                    {"name": name, "weight": weight, "eligible_pairs": len(frames)}
                    for name, weight, frames in zip(
                        relation_sampling.names,
                        relation_sampling.group_weights,
                        relation_sampling.frame_groups,
                        strict=True,
                    )
                ],
            }
            (cfg.output_dir / "semantic_view_runtime.json").write_text(
                json.dumps(semantic_record, indent=2), encoding="utf-8"
            )
            (cfg.output_dir / "semantic_views.json").write_bytes(semantic_views.path.read_bytes())
    completion_sampling = (
        None if semantic_views is not None else resolve_task_complete_sampling(dataset, cfg.trainable_config)
    )
    capped_train_to = completion_sampling[0] if completion_sampling is not None else None
    train_start_counts = completion_sampling[1] if completion_sampling is not None else None
    if is_main_process and train_start_counts is not None:
        retained = sum(train_start_counts.values())
        logging.info(
            "Explicit task-completion sampling: retained %d chunk starts across %d train episodes "
            "(post-completion input tail cap=%s seconds)",
            retained,
            len(train_start_counts),
            cfg.trainable_config.task_complete_sample_tail_seconds,
        )
    saved_action_bool_priors = dict(cfg.trainable_config.action_bool_true_fractions)
    action_bool_balance = configure_action_bool_balance(
        cfg,
        dataset,
        train_start_counts,
        exclude_task_status=semantic_views is not None,
        semantic_views=semantic_views,
        semantic_phases=cfg.dataset.semantic_phases,
        semantic_view_kind_weights=cfg.dataset.semantic_view_kind_weights,
        semantic_state_instruction_matrix=cfg.dataset.semantic_state_instruction_matrix,
        relation_sampling=relation_sampling,
    )
    if semantic_views is not None:
        selected_episodes = dataset.episodes or list(range(dataset.meta.total_episodes))
        episode_lengths = {
            episode: int(dataset.meta.episodes[episode]["dataset_to_index"])
            - int(dataset.meta.episodes[episode]["dataset_from_index"])
            for episode in selected_episodes
        }
        status_priors = semantic_status_priors(
            semantic_views,
            episode_lengths,
            action_horizon=cfg.trainable_config.chunk_size,
            view_kind_weights=cfg.dataset.semantic_view_kind_weights,
            state_instruction_matrix=cfg.dataset.semantic_state_instruction_matrix,
            phases=cfg.dataset.semantic_phases,
            phase_weights=cfg.dataset.semantic_phase_weights,
            source_weights=cfg.dataset.semantic_source_weights,
            relation_sampling=relation_sampling,
        )
        cfg.trainable_config.action_bool_true_fractions.update(status_priors)
        current_action_bool_priors = dict(cfg.trainable_config.action_bool_true_fractions)
        if (
            cfg.resume
            and not cfg.resume_with_updated_dataset
            and saved_action_bool_priors
            and saved_action_bool_priors != current_action_bool_priors
        ):
            raise ValueError(
                "Resume train-split boolean priors disagree with the checkpoint: "
                f"checkpoint={saved_action_bool_priors}, current={current_action_bool_priors}"
            )
        if (
            cfg.resume
            and cfg.resume_with_updated_dataset
            and saved_action_bool_priors != current_action_bool_priors
        ):
            logging.warning(
                "Resuming with an explicitly updated semantic dataset: replacing checkpoint "
                "boolean priors (%s) with freshly measured priors (%s)",
                saved_action_bool_priors,
                current_action_bool_priors,
            )
        logging.info("Semantic-view status priors: %s", status_priors)
    if is_main_process and action_bool_balance is not None:
        for name, balance in action_bool_balance.items():
            logging.info(
                "%s train-split balance: positive=%d, negative=%d, true_fraction=%.6f, "
                "effective_true_weight=%.4f, effective_false_weight=%.4f",
                name,
                balance["positive_labels"],
                balance["negative_labels"],
                balance["true_fraction"],
                balance["true_weight"],
                balance["false_weight"],
            )

    if cfg.is_reward_model_training:
        if is_main_process:
            logging.info("Creating reward model")
        from lerobot.rewards import make_reward_model

        policy = make_reward_model(
            cfg=cfg.reward_model,
            dataset_stats=dataset.meta.stats,
            dataset_meta=dataset.meta,
        )
        if not policy.is_trainable:
            raise ValueError(
                f"Reward model '{policy.name}' is zero-shot and cannot be trained via lerobot-train. "
                "Use it directly for inference via compute_reward() (e.g. offline precompute)."
            )
    else:
        if is_main_process:
            logging.info("Creating policy")
        policy = make_policy(
            cfg=cfg.policy,
            ds_meta=dataset.meta,
            rename_map=cfg.rename_map,
        )
        deployment_metadata = getattr(policy.config, "deployment_metadata", None)
        if is_main_process and callable(deployment_metadata):
            resolved_deployment_metadata = deployment_metadata()
            logging.info("PI0.5 deployment metadata: %s", resolved_deployment_metadata)
            cfg.output_dir.mkdir(parents=True, exist_ok=True)
            (cfg.output_dir / "pi05_deployment_metadata.json").write_text(
                json.dumps(resolved_deployment_metadata, indent=2), encoding="utf-8"
            )

        if is_main_process:
            action_chunk_size = int(policy.config.chunk_size)
            action_steps_to_execute = int(policy.config.n_action_steps)
            control_frequency_hz = float(policy.config.control_frequency_hz)
            action_dt = 1.0 / control_frequency_hz
            logging.info(
                "Policy temporal semantics: dataset_fps=%g, control_frequency_hz=%g, action_dt=%.6fs, "
                "chunk_size=%d (%.3fs horizon), n_action_steps=%d (%.3fs before replanning)",
                float(dataset.meta.fps),
                control_frequency_hz,
                action_dt,
                action_chunk_size,
                action_chunk_size * action_dt,
                action_steps_to_execute,
                action_steps_to_execute * action_dt,
            )
            if getattr(policy.config, "b2_action_representation", None) == "pose_delta":
                logging.info(
                    "B2 pose-delta source: SE(2) integration of commanded body twist",
                )

    transformed_action_stats_payload = None
    if (
        not cfg.is_reward_model_training
        and isinstance(policy.config, PI05Config)
        and policy.config.io_schema_resolved
        and policy.config.z1_action_representation in {"ee_delta", "ee_state_delta"}
    ):
        output_stats_path = cfg.output_dir / PI05_TRANSFORMED_ACTION_STATS_NAME
        def measure_and_save_transformed_action_stats():
            if cfg.resume:
                restored = restore_immutable_resume_statistics(
                    cfg.checkpoint_path / PRETRAINED_MODEL_DIR / PI05_TRANSFORMED_ACTION_STATS_NAME,
                    dataset, policy.config, cfg, semantic_views=semantic_views,
                    semantic_phases=cfg.dataset.semantic_phases,
                    semantic_view_kind_weights=cfg.dataset.semantic_view_kind_weights,
                    semantic_state_instruction_matrix=cfg.dataset.semantic_state_instruction_matrix,
                )
                if restored is not None:
                    save_transformed_action_stats(restored, output_stats_path)
                    logging.info("Reused checkpoint-local action normalization after immutable release, sampling, split and schema validation; no episode traversal")
                    return restored
            elif cfg.initialization_stats_path is not None:
                restored = restore_immutable_initialization_statistics(
                    cfg.initialization_stats_path, dataset, policy.config, cfg,
                    semantic_views=semantic_views, semantic_phases=cfg.dataset.semantic_phases,
                    semantic_view_kind_weights=cfg.dataset.semantic_view_kind_weights,
                    semantic_state_instruction_matrix=cfg.dataset.semantic_state_instruction_matrix,
                )
                save_transformed_action_stats(restored, output_stats_path)
                logging.info("Reused complete initialization statistics after immutable identity checks; fresh model/optimizer/run, no episode traversal")
                return restored
            logging.info("Traversing continuous episodes for exact transformed-action statistics")
            measured_action_stats_payload = compute_transformed_action_stats(
                dataset,
                policy.config,
                semantic_views=semantic_views,
                semantic_phases=cfg.dataset.semantic_phases,
                semantic_view_kind_weights=cfg.dataset.semantic_view_kind_weights,
                semantic_state_instruction_matrix=cfg.dataset.semantic_state_instruction_matrix,
            )
            resume_stats_path = (
                cfg.checkpoint_path / PRETRAINED_MODEL_DIR / PI05_TRANSFORMED_ACTION_STATS_NAME
                if cfg.resume
                else None
            )
            if resume_stats_path is not None:
                if not resume_stats_path.is_file():
                    raise FileNotFoundError(
                        "Cannot resume EE-delta training without checkpoint-local transformed-action "
                        f"statistics: {resume_stats_path}"
                    )
                saved_action_stats_payload = load_transformed_action_stats(resume_stats_path)
                if cfg.resume_with_updated_dataset or cfg.resume_ee_reference_only:
                    schema_matches = transformed_action_schemas_equal(
                        saved_action_stats_payload, measured_action_stats_payload,
                        allow_ee_source_update=(cfg.resume_with_updated_training_objective and not cfg.wandb.resume_training_run),
                        allow_ee_reference_fallback_update=(cfg.resume_with_updated_training_objective and not cfg.wandb.resume_training_run),
                        allow_ee_reference_input_update=cfg.resume_ee_reference_only,
                    )
                    task_complete_extension = is_task_status_schema_extension(
                        saved_action_stats_payload, measured_action_stats_payload
                    )
                    if not schema_matches and not task_complete_extension:
                        raise ValueError(
                            "Cannot resume with an updated dataset when the transformed-action schema changed"
                        )
                    if task_complete_extension:
                        logging.info(
                            "Extending the resumed action schema with task status outputs while preserving the "
                            "checkpoint model and optimizer state"
                        )
                    logging.warning(
                        "Resuming with explicitly updated preprocessing (%s): replacing checkpoint transformed-action "
                        "statistics (%d frames, %d episodes) with freshly measured statistics "
                        "(%d frames, %d episodes)",
                        "EE reference input" if cfg.resume_ee_reference_only else "dataset",
                        saved_action_stats_payload["dataset"]["num_frames"],
                        saved_action_stats_payload["dataset"]["num_episodes"],
                        measured_action_stats_payload["dataset"]["num_frames"],
                        measured_action_stats_payload["dataset"]["num_episodes"],
                    )
                    transformed_action_stats_payload = measured_action_stats_payload
                else:
                    transformed_action_stats_payload = saved_action_stats_payload
                    validate_transformed_action_stats(
                        transformed_action_stats_payload, dataset, policy.config
                    )
                    assert_transformed_action_stats_equal(
                        transformed_action_stats_payload, measured_action_stats_payload
                    )
            else:
                transformed_action_stats_payload = measured_action_stats_payload
            save_transformed_action_stats(transformed_action_stats_payload, output_stats_path)
            counts = transformed_action_stats_payload["counts"]
            logging.info(
                "Measured transformed-action statistics from %d transitions (%d EE-valid at both endpoints)",
                counts["all_transitions"],
                transformed_action_stats_ee_valid_count(transformed_action_stats_payload),
            )
            return transformed_action_stats_payload

        transformed_action_stats_payload = run_main_process_preprocessing(
            measure_and_save_transformed_action_stats
        )
        if not is_main_process:
            transformed_action_stats_payload = load_transformed_action_stats(output_stats_path)
            validate_transformed_action_stats(transformed_action_stats_payload, dataset, policy.config)

    if is_main_process and wandb_logger:
        wandb_logger.update_config(
            {
                "runtime/dataset_num_frames": int(dataset.num_frames),
                "runtime/dataset_num_episodes": int(dataset.num_episodes),
                "runtime/dataset_fps": float(dataset.meta.fps),
                "runtime/dataset_camera_keys": list(dataset.meta.camera_keys),
                "runtime/dataset_features": dataset.meta.features,
                "runtime/task_variants_enabled": bool(task_variants),
                "runtime/task_variant_episodes": len(task_variants),
                "runtime/random_task_variant": cfg.dataset.random_task_variant,
                "runtime/eval_task_variant": cfg.dataset.eval_task_variant,
                "runtime/policy_input_features": {
                    key: {"type": value.type.value, "shape": list(value.shape)}
                    for key, value in policy.config.input_features.items()
                }
                if not cfg.is_reward_model_training
                else None,
                "runtime/policy_output_features": {
                    key: {"type": value.type.value, "shape": list(value.shape)}
                    for key, value in policy.config.output_features.items()
                }
                if not cfg.is_reward_model_training
                else None,
                "runtime/pi05_deployment_metadata": (
                    policy.config.deployment_metadata()
                    if not cfg.is_reward_model_training
                    and callable(getattr(policy.config, "deployment_metadata", None))
                    else None
                ),
                "runtime/per_device_batch_size": cfg.batch_size,
                "runtime/gradient_accumulation_steps": cfg.gradient_accumulation_steps,
                "runtime/effective_batch_size": (
                    cfg.batch_size * cfg.gradient_accumulation_steps * accelerator.num_processes
                ),
                "runtime/num_processes": accelerator.num_processes,
                "runtime/action_bool_balance": action_bool_balance,
                "runtime/action_dt_seconds": (
                    1.0 / float(policy.config.control_frequency_hz)
                    if not cfg.is_reward_model_training
                    else None
                ),
                "runtime/action_chunk_size": (
                    int(policy.config.chunk_size) if not cfg.is_reward_model_training else None
                ),
                "runtime/action_horizon_seconds": (
                    int(policy.config.chunk_size) / float(policy.config.control_frequency_hz)
                    if not cfg.is_reward_model_training
                    else None
                ),
                "runtime/action_steps_to_execute": (
                    int(policy.config.n_action_steps) if not cfg.is_reward_model_training else None
                ),
                "runtime/replan_interval_seconds": (
                    int(policy.config.n_action_steps) / float(policy.config.control_frequency_hz)
                    if not cfg.is_reward_model_training
                    else None
                ),
                "runtime/b2_pose_delta_source": (
                    "commanded_body_twist_se2_integration"
                    if not cfg.is_reward_model_training
                    and getattr(policy.config, "b2_action_representation", None) == "pose_delta"
                    else None
                ),
            }
        )

    if cfg.peft is not None:
        if cfg.is_reward_model_training:
            raise ValueError("PEFT is only supported for policy training. ")
        from peft import PeftModel

        if isinstance(policy, PeftModel):
            logging.info("PEFT adapter already loaded from checkpoint, skipping wrap_with_peft.")
        else:
            logging.info("Using PEFT! Wrapping model.")
            peft_cli_overrides = dataclasses.asdict(cfg.peft)
            policy = policy.wrap_with_peft(peft_cli_overrides=peft_cli_overrides)

    model_initialization = None
    if cfg.model_init_checkpoint is not None and cfg.resume:
        model_initialization = json.loads(
            (cfg.checkpoint_path / PRETRAINED_MODEL_DIR / "model_initialization.json").read_text()
        )
    if cfg.model_init_checkpoint is not None and not cfg.resume:
        from lerobot.common.model_initialization import initialize_model_weights
        model_initialization = initialize_model_weights(policy, cfg.model_init_checkpoint, resume=cfg.resume)
        if cfg.steps <= model_initialization["source_step"]:
            raise ValueError("Training target must be greater than the model initialization step")
        if is_main_process:
            (cfg.output_dir / "model_initialization.json").write_text(json.dumps(model_initialization, indent=2) + "\n")
            logging.info("Weights-only initialization: %s", model_initialization)

    # Wait for all processes to finish model creation before continuing
    profile_audit = None
    if "LEROBOT_TRAINING_PROFILE" in os.environ:
        from lerobot.common.training_profile import audit_training_profile

        profile_audit = audit_training_profile(
            cfg, policy, Path(os.environ["LEROBOT_TRAINING_PROFILE"]), accelerator.num_processes
        )
        if is_main_process:
            (cfg.output_dir / "training_profile_audit.json").write_text(
                json.dumps(profile_audit, indent=2) + "\n"
            )
            logging.info("Mainline training profile audit PASSED: %s", profile_audit["checked_fields"])
    accelerator.wait_for_everyone()

    active_cfg = cfg.trainable_config
    processor_pretrained_path = active_cfg.pretrained_path

    processor_kwargs = {}
    if (processor_pretrained_path and not cfg.resume) or not processor_pretrained_path:
        processor_kwargs["dataset_stats"] = dataset.meta.stats
    # The configured PI0.5 I/O schema derives selected state/action statistics
    # from the unchanged dataset stats. This is also required on resume because
    # the generic checkpoint overrides below are built from raw stats.
    if getattr(active_cfg, "io_schema_resolved", False):
        processor_kwargs["dataset_stats"] = dataset.meta.stats
        if transformed_action_stats_payload is not None:
            processor_kwargs["transformed_action_stats"] = transformed_action_stats_payload["stats"][ACTION]

    if cfg.is_reward_model_training:
        processor_kwargs["dataset_meta"] = dataset.meta

    if not cfg.is_reward_model_training and processor_pretrained_path is not None:
        preprocessor_overrides = {
            "device_processor": {"device": device.type},
            "normalizer_processor": {
                "stats": dataset.meta.stats,
                "features": {**policy.config.input_features, **policy.config.output_features},
                "norm_map": policy.config.normalization_mapping,
            },
            "rename_observations_processor": {"rename_map": cfg.rename_map},
        }
        if isinstance(active_cfg, PI05Config) and not cfg.resume:
            # Only a new training run may choose a new prompt contract. Resume
            # inherits the checkpoint, including legacy implicit defaults.
            preprocessor_overrides["pi05_prepare_state_tokenizer_processor_step"] = {
                "max_state_dim": active_cfg.max_state_dim,
                "continuous_state_memory": active_cfg.state_action_encoding == "continuous",
            }
        postprocessor_overrides = {
            "unnormalizer_processor": {
                "stats": dataset.meta.stats,
                "features": policy.config.output_features,
                "norm_map": policy.config.normalization_mapping,
            },
        }
        if getattr(active_cfg, "use_relative_actions", False):
            preprocessor_overrides["relative_actions_processor"] = {
                "enabled": True,
                "exclude_joints": getattr(active_cfg, "relative_exclude_joints", []),
                "action_names": getattr(active_cfg, "action_feature_names", None),
            }
            postprocessor_overrides["absolute_actions_processor"] = {"enabled": True}
        processor_kwargs["preprocessor_overrides"] = preprocessor_overrides
        processor_kwargs["postprocessor_overrides"] = postprocessor_overrides

    if cfg.is_reward_model_training:
        preprocessor, postprocessor = make_reward_pre_post_processors(
            cfg.reward_model,
            **processor_kwargs,
        )
    else:
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=cfg.policy,
            pretrained_path=processor_pretrained_path,
            pretrained_revision=getattr(cfg.policy, "pretrained_revision", None),
            **processor_kwargs,
        )

    _configure_quantile_fallback_for_training(
        preprocessor,
        postprocessor,
        resume=cfg.resume,
        is_reward_model_training=cfg.is_reward_model_training,
    )

    if is_main_process:
        logging.info("Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)

    # Create sample weighter if configured (e.g., for RA-BC training)
    sample_weighter = None
    if cfg.sample_weighting is not None:
        from lerobot.utils.sample_weighting import make_sample_weighter

        if is_main_process:
            logging.info(f"Creating sample weighter: {cfg.sample_weighting.type}")
        sample_weighter = make_sample_weighter(
            cfg.sample_weighting,
            policy,
            device,
            dataset_root=cfg.dataset.root,
            dataset_repo_id=cfg.dataset.repo_id,
        )

    step = 0  # number of policy updates (forward + backward + optim)
    if model_initialization is not None:
        step = model_initialization["source_step"]

    if cfg.resume:
        # Under FSDP the optimizer state is sharded and must be loaded after `accelerator.prepare()`
        # (see load_fsdp_optimizer_state below), so skip the optimizer here and load it then.
        is_fsdp = accelerator.distributed_type == DistributedType.FSDP
        step, optimizer, lr_scheduler = load_training_state(
            cfg.checkpoint_path, optimizer, lr_scheduler, load_optimizer=not is_fsdp
        )

    num_learnable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    num_total_params = sum(p.numel() for p in policy.parameters())

    if is_main_process:
        logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")
        if cfg.env is not None:
            logging.info(f"{cfg.env.task=}")
            logging.info("Creating environment processors")
            env_preprocessor, env_postprocessor = make_env_pre_post_processors(
                env_cfg=cfg.env, policy_cfg=cfg.policy
            )
        logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
        logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
        logging.info(f"{dataset.num_episodes=}")
        num_processes = accelerator.num_processes
        effective_bs = cfg.batch_size * cfg.gradient_accumulation_steps * num_processes
        logging.info(
            "Effective batch size: "
            f"{cfg.batch_size} x grad_accum {cfg.gradient_accumulation_steps} x {num_processes} = "
            f"{effective_bs}"
        )
        logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
        logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    # create dataloader for offline training
    mixture_sources = None
    if not cfg.dataset.streaming:
        shuffle = False
        sampler, mixture_sources = make_offline_sampler(
            cfg, dataset, semantic_views, relation_sampling, capped_train_to, is_main_process=is_main_process
        )
        if cfg.resume and step > 0:
            # The resume offset depends on the (num_processes, batch_size) that produced `step`, so
            # use the values recorded in the checkpoint (falling back to the current ones for older
            # ckpts that did not store them).
            saved_num_processes = load_training_num_processes(cfg.checkpoint_path)
            saved_batch_size = load_training_batch_size(cfg.checkpoint_path)
            ckpt_num_processes = saved_num_processes or accelerator.num_processes
            current_sampler_batch_size = cfg.batch_size * cfg.gradient_accumulation_steps
            ckpt_batch_size = saved_batch_size or current_sampler_batch_size
            if is_main_process and saved_num_processes not in (None, accelerator.num_processes):
                logging.warning(
                    f"Resuming with num_processes={accelerator.num_processes} but the checkpoint was "
                    f"written with num_processes={saved_num_processes}. The data order resumes at the "
                    "right epoch/offset, but per-rank sample-exactness requires the same world size."
                )
            if is_main_process and saved_batch_size not in (None, current_sampler_batch_size):
                logging.warning(
                    f"Resuming with per-step sampler batch size={current_sampler_batch_size} "
                    f"(batch_size={cfg.batch_size}, "
                    f"gradient_accumulation_steps={cfg.gradient_accumulation_steps}) but the checkpoint "
                    f"was written with batch_size={saved_batch_size}. The data order resumes at the "
                    "right epoch/offset, but per-rank sample-exactness requires the same per-step "
                    "sampler batch size."
                )
            sampler_updates = step - (model_initialization["source_step"] if model_initialization else 0)
            sampler_state = compute_sampler_state(sampler_updates, len(sampler), ckpt_batch_size, ckpt_num_processes)
            sampler.load_state_dict(sampler_state)
            if is_main_process:
                logging.info(
                    f"Resuming data order at epoch {sampler_state['epoch']}, "
                    f"sample {sampler_state['start_index']}"
                )
    else:
        shuffle = True
        sampler = None

    semantic_sources = mixture_sources
    if semantic_sources is None:
        dataset_mixture_path = dataset.root / "meta/dataset_mixture.json"
        if dataset_mixture_path.is_file():
            semantic_sources = load_dataset_mixture_manifest(
                dataset_mixture_path,
                num_episodes=dataset.meta.total_episodes,
            )
    semantic_metadata = build_episode_semantic_lookup(dataset, semantic_sources)
    if semantic_views is not None:
        episode_semantic_lookup, semantic_names = None, semantic_views.semantic_names
    elif semantic_metadata is None:
        episode_semantic_lookup, semantic_names = None, ()
    else:
        episode_semantic_lookup, semantic_names = semantic_metadata

    physical_eval_group_names: tuple[str, ...]
    if semantic_views is not None:
        # Entry lookback can legitimately validate frames in the predecessor
        # stage. Preserve its physical label rather than relabeling completion.
        physical_eval_group_names = tuple(
            dict.fromkeys(
                segment.phase
                for segments in (semantic_views.physical_segments or semantic_views.segments).values()
                for segment in segments
            )
        )
    else:
        physical_eval_group_names = semantic_names or ("all",)

    # Only swap in the language-aware collate when the dataset actually
    # declares language columns; otherwise stay on PyTorch's default
    # collate so non-language training runs are unaffected.
    collate_fn = lerobot_collate_fn if dataset.meta.has_language_columns else None
    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=shuffle and not cfg.dataset.streaming,
        sampler=sampler,
        pin_memory=device.type == "cuda",
        multiprocessing_context=training_worker_context(device.type, cfg.num_workers),
        drop_last=False,
        collate_fn=collate_fn,
        prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
        persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
    )

    # Build eval dataloader if a held-out split exists
    eval_dataloader = None
    physical_eval_selected_indices: set[int] = set()
    if eval_dataset is not None and cfg.eval_steps > 0:
        eval_ds = eval_dataset
        eval_completion_sampling = (
            None
            if semantic_views is not None
            else resolve_task_complete_sampling(eval_dataset, cfg.trainable_config)
        )
        eval_relation_sampling = make_semantic_relation_sampling(
            cfg, eval_dataset, eval_semantic_views, is_main_process=is_main_process
        )
        validate_loss_sampling_groups(relation_sampling, eval_relation_sampling)
        eval_sampler, _ = make_offline_sampler(
            cfg, eval_dataset, eval_semantic_views, eval_relation_sampling,
            None if eval_completion_sampling is None else eval_completion_sampling[0],
            is_main_process=is_main_process,
        )
        selected = eval_sampler.fixed_eval_indices(
            cfg.max_eval_samples, seed=cfg.seed if cfg.seed is not None else 0
        )
        eval_ds = torch.utils.data.Subset(eval_dataset, selected)
        if is_main_process:
            (cfg.output_dir / "validation_sampling.json").write_text(json.dumps({
                "format": "lerobot.validation_sampling", "version": 1,
                "policy": "shared_training_sampler_v1", "samples": len(selected),
                "seed": cfg.seed, "indices": selected,
                "groups": [] if eval_relation_sampling is None else [
                    {"name": name, "weight": weight, "eligible_pairs": len(frames)}
                    for name, weight, frames in zip(
                        eval_relation_sampling.names, eval_relation_sampling.group_weights,
                        eval_relation_sampling.frame_groups, strict=True,
                    )
                ],
                "stage_entry_starts": {} if eval_semantic_views is None else {
                    f"{episode}/{phase}": start for (episode, phase), start
                    in eval_semantic_views.stage_entry_starts.items()
                },
                "training_input_augmentation": True,
            }, indent=2) + "\n")
            logging.info("Validation: %d fixed samples drawn using the shared training sampling policy", len(selected))

        if (
            cfg.physical_eval_samples > 0
            and isinstance(active_cfg, PI05Config)
            and active_cfg.io_schema_resolved
        ):
            physical_eval_selected_indices = _select_physical_eval_indices(
                eval_dataset,
                eval_ds,
                max_samples=cfg.physical_eval_samples,
                semantic_views=eval_semantic_views,
                episode_semantic_lookup=episode_semantic_lookup,
                semantic_names=semantic_names,
            )
            if is_main_process:
                logging.info(
                    "Physical validation: selected %d fixed, stage-balanced observations",
                    len(physical_eval_selected_indices),
                )

        eval_collate_fn = lerobot_collate_fn if dataset.meta.has_language_columns else None
        eval_dataloader = torch.utils.data.DataLoader(
            eval_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
            multiprocessing_context=training_worker_context(device.type, cfg.num_workers),
            drop_last=False,
            collate_fn=eval_collate_fn,
            prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
            persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
        )

    # Prepare everything with accelerator
    accelerator.wait_for_everyone()
    if eval_dataloader is not None:
        policy, optimizer, dataloader, lr_scheduler, eval_dataloader = accelerator.prepare(
            policy, optimizer, dataloader, lr_scheduler, eval_dataloader
        )
    else:
        policy, optimizer, dataloader, lr_scheduler = accelerator.prepare(
            policy, optimizer, dataloader, lr_scheduler
        )

    # FSDP optimizer state is sharded across ranks, so it can only be loaded once the optimizer and
    # model are FSDP-wrapped (i.e. after `prepare`). Collective: every rank must participate.
    if cfg.resume and accelerator.distributed_type == DistributedType.FSDP:
        load_fsdp_optimizer_state(policy, optimizer, cfg.checkpoint_path)

    dl_iter = cycle(dataloader)

    policy.train()

    train_metrics = {
        # Per-rank loss reflects only one shard of the global batch; mean recovers the loss DDP
        # is actually optimizing. grad_norm and lr are already identical on every rank (post
        # gradient sync / deterministic scheduler) so reducing them would be a no-op collective.
        "loss": AverageMeter("loss", ":.3f", reduction="mean"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        # Report the slowest rank for bottleneck-style timings so multi-GPU runs surface the
        # true straggler instead of rank 0's view.
        "update_s": AverageMeter("updt_s", ":.3f", reduction="max"),
        "dataloading_s": AverageMeter("data_s", ":.3f", reduction="max"),
        # Derived from the post-reduce max step time; set once per log window on the main rank.
        "samples_per_s": AverageMeter("smp/s", ":.0f"),
        "task_variant_applied": AverageMeter("task_var", ":.0f", reduction="sum"),
    }
    if torch.cuda.is_available():
        # max() because headroom is gated by the worst-case rank.
        train_metrics["gpu_mem_gb"] = AverageMeter("mem_gb", ":.2f", reduction="max")
    semantic_loss_logging_enabled = (
        (episode_semantic_lookup is not None or semantic_views is not None)
        and isinstance(active_cfg, PI05Config)
        and active_cfg.discrete_action_training_mode == "continuous_flow"
        and active_cfg.action_loss_schema not in {"off", "uniform_valid"}
    )
    if semantic_loss_logging_enabled:
        action_names = set(active_cfg.action_feature_names or [])
        loss_parts = ["b2"]
        if any(name.startswith("height_invariant_ee_") for name in action_names):
            loss_parts.append("ee")
        loss_parts.extend(
            name
            for name in (
                "arm_teleop_inactive",
                "arm_reset",
                "gripper_target",
                "task_complete",
                "task_blocked",
            )
            if name in action_names
        )
        for semantic_name in semantic_names:
            for part_name in loss_parts:
                for metric_prefix in ("loss_contribution", "loss_mean"):
                    key = f"{metric_prefix}/train/{semantic_name}/{part_name}"
                    train_metrics[key] = AverageMeter(key, ":.4f", reduction="mean")

    # Keep global batch size for logging; MetricsTracker handles world size internally.
    effective_batch_size = cfg.batch_size * cfg.gradient_accumulation_steps * accelerator.num_processes
    train_tracker = MetricsTracker(
        cfg.batch_size * cfg.gradient_accumulation_steps,
        dataset.num_frames,
        dataset.num_episodes,
        train_metrics,
        initial_step=step,
        accelerator=accelerator,
    )

    if is_main_process:
        progbar = tqdm(
            total=cfg.steps - step,
            desc="Training",
            unit="step",
            disable=inside_slurm(),
            position=0,
            leave=True,
        )
        logging.info(
            f"Start offline training on a fixed dataset, with effective batch size: {effective_batch_size}"
        )

    semantic_input_audit = None
    if is_main_process and semantic_views is not None and cfg.dataset.semantic_state_instruction_matrix:
        from lerobot.common.semantic_input_audit import SemanticInputAudit
        from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
        from lerobot.processor.tokenizer_processor import TokenizerProcessorStep
        tokenizers = [processor.input_tokenizer for processor in preprocessor.steps if isinstance(processor, TokenizerProcessorStep)]
        if len(tokenizers) != 1:
            raise ValueError("Semantic input audit requires one tokenizer")
        prompt_steps = [processor for processor in preprocessor.steps
                        if isinstance(processor, Pi05PrepareStateTokenizerProcessorStep)]
        if len(prompt_steps) != 1:
            raise ValueError("Semantic input audit requires one PI05 prompt processor")
        semantic_input_audit = SemanticInputAudit(
            semantic_views, cfg.dataset.semantic_state_instruction_matrix, tokenizers[0],
            cfg.output_dir / "semantic_input_audit.json",
            # Historical continuous-MEM checkpoints may still tokenize state.
            # Audit the restored processor contract, not the architecture alone.
            continuous_state_memory=prompt_steps[0].continuous_state_memory,
        )

    for _ in range(step, cfg.steps):
        start_time = time.perf_counter()
        output_dict = None
        optimizer.zero_grad()
        for accum_idx in range(cfg.gradient_accumulation_steps):
            flight_recorder.begin(step, accum_idx)
            batch = next(dl_iter)
            for cam_key in dataset.meta.camera_keys:
                if cam_key in batch and batch[cam_key].dtype == torch.uint8:
                    batch[cam_key] = batch[cam_key].to(dtype=torch.float32) / 255.0
            train_tracker.task_variant_applied = apply_task_variants_to_batch(
                batch,
                task_variants,
                step=step * cfg.gradient_accumulation_steps + accum_idx,
                seed=cfg.seed,
                randomize=cfg.dataset.random_task_variant,
            )
            if semantic_views is not None:
                semantic_counts = apply_semantic_views_to_batch(
                    batch,
                    semantic_views,
                    step=step * cfg.gradient_accumulation_steps + accum_idx,
                    seed=cfg.seed if cfg.seed is not None else 0,
                    randomize=cfg.dataset.random_semantic_view,
                    view_kind_weights=cfg.dataset.semantic_view_kind_weights,
                    state_instruction_matrix=cfg.dataset.semantic_state_instruction_matrix,
                    action_history_length=(command_lookup_frames(cfg.policy)
                        if command_memory_enabled(cfg.policy) else 0),
                )
                train_tracker.task_variant_applied = sum(semantic_counts.values()) - semantic_counts["hold"]
            selected_natural_language = list(batch["task"]) if semantic_input_audit is not None else None
            if history_reset_targets:
                reset_presets.attach_history(batch, cfg.policy)
            if isinstance(cfg.policy, PI05Config) and cfg.policy.history_pause_max_steps > 0:
                batch = augment_history_pause(batch, cfg.policy)
            batch = preprocessor(batch)
            if semantic_input_audit is not None:
                semantic_input_audit.record(batch, selected_natural_language, step)
            if reset_presets is not None and cfg.policy.action_predict_reset_preset:
                reset_presets.attach(
                    batch, action_names=cfg.policy.action_feature_names,
                    fps=dataset.fps, action_dt=cfg.policy.action_dt_seconds,
                )
            if semantic_views is not None:
                attach_semantic_view_loss_semantics(batch, semantic_views.semantic_names)
            else:
                attach_loss_semantics(batch, episode_semantic_lookup, semantic_names)
            flight_recorder.batch(batch)
            train_tracker.dataloading_s = time.perf_counter() - start_time

            train_tracker, output_dict = update_policy(
                train_tracker,
                policy,
                batch,
                optimizer,
                cfg.optimizer.grad_clip_norm,
                accelerator=accelerator,
                lr_scheduler=lr_scheduler,
                sample_weighter=sample_weighter,
                loss_scale=float(cfg.gradient_accumulation_steps),
                optimizer_step=accum_idx == cfg.gradient_accumulation_steps - 1,
            )
            start_time = time.perf_counter()

        # Note: eval and checkpoint happens *after* the `step`th training update has completed, so we
        # increment `step` here.
        step += 1
        if is_main_process:
            progbar.update(1)
        train_tracker.step()
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps
        is_env_eval_step = cfg.env_eval_freq > 0 and step % cfg.env_eval_freq == 0
        is_eval_step = cfg.eval_steps > 0 and eval_dataloader is not None and step % cfg.eval_steps == 0

        if is_log_step:
            # Collective reduce must run on every rank, before the main-process gate below.
            train_tracker.reduce_across_ranks()
            if is_main_process:
                # Cluster-wide throughput, derived from the already-reduced (max) step time so it
                # reflects the slowest rank — which is what actually gates the next iteration.
                step_time = (
                    train_tracker.update_s.avg + train_tracker.dataloading_s.avg
                ) * cfg.gradient_accumulation_steps
                if step_time > 0:
                    train_tracker.samples_per_s = effective_batch_size / step_time
                logging.info(train_tracker)
                if wandb_logger:
                    wandb_log_dict = _wandb_train_metrics(
                        train_tracker.to_dict(),
                        output_dict,
                        getattr(active_cfg, "action_feature_names", None),
                    )
                    if sample_weighter is not None:
                        weighter_stats = sample_weighter.get_stats()
                        wandb_log_dict.update(
                            {f"sample_weighting/{key}": value for key, value in weighter_stats.items()}
                        )
                    wandb_logger.log_grouped_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        if is_eval_step:
            policy.eval()
            eval_loss_sum = 0.0
            n_eval_batches = 0
            eval_policy_metric_sums: dict[str, float] = {}
            eval_action_dimension_sums: torch.Tensor | None = None
            physical_eval_enabled = (
                cfg.physical_eval_samples > 0
                and isinstance(active_cfg, PI05Config)
                and active_cfg.io_schema_resolved
            )
            physical_names = (
                physical_metric_names(active_cfg.action_feature_names or []) if physical_eval_enabled else ()
            )
            physical_sums: dict[str, dict[str, list[float]]] = {
                group: {name: [0.0, 0.0] for name in physical_names} for group in physical_eval_group_names
            }
            physical_sample_counts = dict.fromkeys(physical_eval_group_names, 0)
            physical_batch_index = 0
            rng_devices = [device] if device.type == "cuda" else []
            # Stochastic input validation must not change the next training draw.
            with torch.random.fork_rng(devices=rng_devices), torch.no_grad(), accelerator.autocast():
                eval_seed = int(cfg.seed or 0) + accelerator.process_index
                torch.random.default_generator.manual_seed(eval_seed)
                if device.type == "cuda":
                    torch.cuda.default_generators[device.index or 0].manual_seed(eval_seed)
                for eval_batch in eval_dataloader:
                    for cam_key in dataset.meta.camera_keys:
                        if cam_key in eval_batch and eval_batch[cam_key].dtype == torch.uint8:
                            eval_batch[cam_key] = eval_batch[cam_key].to(dtype=torch.float32) / 255.0
                    apply_task_variants_to_batch(
                        eval_batch, task_variants, step=0, seed=cfg.seed,
                        randomize=cfg.dataset.random_task_variant,
                    )
                    if semantic_views is not None:
                        apply_semantic_views_to_batch(
                            eval_batch,
                            eval_semantic_views,
                            # Validation uses a stable hash of the physical sample,
                            # covering every enabled intent without changing across eval steps.
                            step=0,
                            seed=cfg.seed if cfg.seed is not None else 0,
                            randomize=cfg.dataset.random_semantic_view,
                            view_kind_weights=cfg.dataset.semantic_view_kind_weights,
                            state_instruction_matrix=cfg.dataset.semantic_state_instruction_matrix,
                            action_history_length=(command_lookup_frames(cfg.policy)
                                if command_memory_enabled(cfg.policy) else 0),
                        )
                    physical_groups = (
                        _physical_eval_groups(
                            eval_batch,
                            semantic_views=eval_semantic_views,
                            episode_semantic_lookup=episode_semantic_lookup,
                            semantic_names=semantic_names,
                        )
                        if physical_eval_enabled
                        else []
                    )
                    physical_absolute_indices = (
                        torch.as_tensor(eval_batch["index"]).reshape(-1).tolist()
                        if physical_eval_enabled
                        else []
                    )
                    if history_reset_targets:
                        reset_presets.attach_history(eval_batch, cfg.policy)
                    if isinstance(cfg.policy, PI05Config) and cfg.policy.history_pause_max_steps > 0:
                        eval_batch = augment_history_pause(eval_batch, cfg.policy)
                    eval_batch = preprocessor(eval_batch)
                    if reset_presets is not None and cfg.policy.action_predict_reset_preset:
                        reset_presets.attach(
                            eval_batch, action_names=cfg.policy.action_feature_names,
                            fps=dataset.fps, action_dt=cfg.policy.action_dt_seconds,
                        )
                    if semantic_views is not None:
                        attach_semantic_view_loss_semantics(eval_batch, semantic_views.semantic_names)
                    else:
                        attach_loss_semantics(eval_batch, episode_semantic_lookup, semantic_names)
                    eval_weights, eval_weight_stats = (
                        (None, None) if sample_weighter is None
                        else sample_weighter.compute_batch_weights(eval_batch)
                    )
                    loss, eval_output = compute_policy_loss(
                        policy, eval_batch, sample_weights=eval_weights, weight_stats=eval_weight_stats,
                        **({"training_inputs": True} if isinstance(active_cfg, PI05Config) else {}),
                    )
                    eval_loss_sum += loss.item()
                    n_eval_batches += 1
                    for key, value in (eval_output or {}).items():
                        if _is_eval_policy_metric(key, value):
                            eval_policy_metric_sums[key] = eval_policy_metric_sums.get(key, 0.0) + value
                    per_dim = (eval_output or {}).get("loss_per_dim")
                    if isinstance(per_dim, (list, tuple)):
                        numeric_per_dim = torch.tensor(
                            [float("nan") if value is None else float(value) for value in per_dim],
                            dtype=torch.float64,
                        )
                        if eval_action_dimension_sums is None:
                            eval_action_dimension_sums = torch.zeros_like(numeric_per_dim)
                        eval_action_dimension_sums += numeric_per_dim

                    if physical_eval_enabled:
                        selected_indices: list[int] = []
                        selected_groups: list[str] = []
                        for row, (group, absolute_index) in enumerate(
                            zip(physical_groups, physical_absolute_indices, strict=True)
                        ):
                            if group not in physical_sample_counts:
                                raise ValueError(f"Unexpected physical validation stage: {group!r}")
                            if int(absolute_index) not in physical_eval_selected_indices:
                                continue
                            physical_sample_counts[group] += 1
                            selected_indices.append(row)
                            selected_groups.append(group)
                        if selected_indices:
                            physical_batch = _slice_physical_eval_batch(eval_batch, selected_indices)
                            normalized_expert = physical_batch.get(ACTION)
                            if not isinstance(normalized_expert, torch.Tensor):
                                raise ValueError("Physical validation batch has no normalized action tensor")
                            inference_policy = accelerator.unwrap_model(policy)
                            generator = torch.Generator(device=device)
                            generator.manual_seed(
                                int(cfg.seed or 0)
                                + accelerator.process_index * 1_000_003
                                + physical_batch_index
                            )
                            noise = torch.randn(
                                len(selected_indices),
                                active_cfg.chunk_size,
                                active_cfg.max_action_dim,
                                dtype=torch.float32,
                                device=device,
                                generator=generator,
                            )
                            normalized_predicted = inference_policy.predict_action_chunk(
                                physical_batch,
                                noise=noise,
                            )
                            expert_physical = _unnormalize_physical_action(normalized_expert, postprocessor)
                            predicted_physical = _unnormalize_physical_action(
                                normalized_predicted, postprocessor
                            )
                            action_is_pad = physical_batch.get(f"{ACTION}_is_pad")
                            valid = (
                                torch.ones(
                                    expert_physical.shape[:2],
                                    dtype=torch.bool,
                                    device=expert_physical.device,
                                )
                                if action_is_pad is None
                                else ~torch.as_tensor(
                                    action_is_pad,
                                    dtype=torch.bool,
                                    device=expert_physical.device,
                                )
                            )
                            ee_valid = physical_batch.get(EE_DELTA_VALID_KEY)
                            for group in set(selected_groups):
                                rows = [
                                    index
                                    for index, selected_group in enumerate(selected_groups)
                                    if selected_group == group
                                ]
                                row_index = torch.as_tensor(rows, dtype=torch.long, device=device)
                                values = physical_action_metric_sums(
                                    expert_physical.index_select(0, row_index),
                                    predicted_physical.index_select(0, row_index),
                                    valid.index_select(0, row_index),
                                    action_names=active_cfg.action_feature_names or [],
                                    b2_representation=active_cfg.b2_action_representation,
                                    z1_representation=active_cfg.z1_action_representation,
                                    ee_rotation_representation=active_cfg.ee_delta_rotation_representation,
                                    action_dt_seconds=float(active_cfg.action_dt_seconds),
                                    ee_valid=(
                                        None
                                        if ee_valid is None
                                        else torch.as_tensor(ee_valid, device=device).index_select(
                                            0, row_index
                                        )
                                    ),
                                )
                                _merge_physical_metric_sums(physical_sums, group, values)
                            physical_batch_index += 1
            eval_loss = eval_loss_sum / max(n_eval_batches, 1)
            eval_loss = torch.tensor(eval_loss, device=device)
            eval_loss = accelerator.reduce(eval_loss, reduction="mean").item()
            eval_metric_means: dict[str, float] = {}
            if eval_policy_metric_sums:
                metric_names = sorted(eval_policy_metric_sums)
                metric_values = torch.tensor(
                    [eval_policy_metric_sums[name] / max(n_eval_batches, 1) for name in metric_names],
                    dtype=torch.float32,
                    device=device,
                )
                metric_values = accelerator.reduce(metric_values, reduction="mean")
                eval_metric_means = dict(zip(metric_names, metric_values.tolist(), strict=True))
            eval_action_dimension_means: dict[str, float] = {}
            action_names = getattr(active_cfg, "action_feature_names", None)
            if eval_action_dimension_sums is not None and action_names is not None:
                if len(eval_action_dimension_sums) != len(action_names):
                    raise ValueError(
                        f"Validation loss_per_dim has {len(eval_action_dimension_sums)} values but "
                        f"the policy defines {len(action_names)} actions"
                    )
                dimension_means = eval_action_dimension_sums / max(n_eval_batches, 1)
                dimension_means = accelerator.reduce(dimension_means.to(device), reduction="mean").cpu()
                eval_action_dimension_means = {
                    name: float(value)
                    for name, value in zip(action_names, dimension_means.tolist(), strict=True)
                    if not np.isnan(value)
                }
            policy.train()

            physical_eval_metrics: dict[str, float | int] = {}
            if physical_eval_enabled:
                flat_names = [(group, name) for group in physical_eval_group_names for name in physical_names]
                flat_values = [value for group, name in flat_names for value in physical_sums[group][name]]
                reduced = accelerator.reduce(
                    torch.tensor(flat_values, dtype=torch.float64, device=device), reduction="sum"
                ).cpu()
                for index, (group, name) in enumerate(flat_names):
                    metric_sum = float(reduced[index * 2])
                    count = int(reduced[index * 2 + 1])
                    if count:
                        physical_eval_metrics[f"physical_validation/{group}/{name}"] = metric_sum / count
                sample_values = accelerator.reduce(
                    torch.tensor(
                        [physical_sample_counts[group] for group in physical_eval_group_names],
                        dtype=torch.long,
                        device=device,
                    ),
                    reduction="sum",
                ).cpu()
                for group, count in zip(physical_eval_group_names, sample_values.tolist(), strict=True):
                    physical_eval_metrics[f"physical_validation/{group}/sample_count"] = int(count)

            if is_main_process:
                logging.info(f"step {step}: eval_loss={eval_loss:.4f}")
                if wandb_logger:
                    wandb_eval_metrics = _wandb_eval_metrics(
                        eval_loss,
                        n_eval_batches,
                        eval_metric_means,
                        eval_action_dimension_means,
                    )
                    wandb_eval_metrics.update(physical_eval_metrics)
                    wandb_logger.log_grouped_dict(wandb_eval_metrics, step)

        if cfg.save_checkpoint and is_saving_step:
            # Under FSDP, gathering the full model + optimizer state dicts is a cross-rank collective,
            # so all ranks must participate; rank 0 then writes the materialized dicts. For DDP /
            # single-GPU the state dicts are saved the normal way inside save_checkpoint.
            is_fsdp = accelerator.distributed_type == DistributedType.FSDP
            if is_fsdp:
                model_state_dict, optim_state_dict = gather_fsdp_state_dicts(policy, optimizer)
            else:
                model_state_dict, optim_state_dict = None, None
            if is_main_process:
                logging.info(f"Checkpoint policy after step {step}")
                checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)

                def save_local_checkpoint_once(
                    checkpoint_dir: Path = checkpoint_dir,
                    step: int = step,
                    model_state_dict: dict | None = model_state_dict,
                    optim_state_dict: dict | None = optim_state_dict,
                ) -> None:
                    # Saving temporarily needs room for both the previous rolling
                    # checkpoint and the new one. Keep the latest complete recovery
                    # point and every configured milestone while freeing obsolete ones.
                    pre_save_removed = []
                    if cfg.keep_last_checkpoints > 0:
                        pre_save_removed = prune_checkpoints(
                            checkpoint_dir.parent,
                            keep_last=max(cfg.keep_last_checkpoints - 1, 1),
                            keep_every_n_steps=cfg.keep_checkpoint_every_n_steps,
                        )
                    if pre_save_removed:
                        logging.info(
                            "Removed obsolete checkpoints before save: %s",
                            ", ".join(path.name for path in pre_save_removed),
                        )
                    save_checkpoint(
                        checkpoint_dir=checkpoint_dir,
                        step=step,
                        cfg=cfg,
                        policy=accelerator.unwrap_model(policy),
                        optimizer=optimizer,
                        scheduler=lr_scheduler,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        num_processes=accelerator.num_processes,
                        batch_size=cfg.batch_size * cfg.gradient_accumulation_steps,
                        model_state_dict=model_state_dict,
                        optim_state_dict=optim_state_dict,
                    )
                    if transformed_action_stats_payload is not None:
                        save_transformed_action_stats(
                            transformed_action_stats_payload,
                            checkpoint_dir / PRETRAINED_MODEL_DIR / PI05_TRANSFORMED_ACTION_STATS_NAME,
                        )
                    if semantic_views is not None:
                        (checkpoint_dir / PRETRAINED_MODEL_DIR / "semantic_views.json").write_bytes(
                            semantic_views.path.read_bytes()
                        )
                    if dataset_split_manifest is not None:
                        (checkpoint_dir / PRETRAINED_MODEL_DIR / "dataset_split.json").write_text(
                            json.dumps(dataset_split_manifest, indent=2) + "\n"
                        )
                    if eval_dataloader is not None:
                        (checkpoint_dir / PRETRAINED_MODEL_DIR / "validation_sampling.json").write_bytes(
                            (cfg.output_dir / "validation_sampling.json").read_bytes()
                        )
                    if reset_presets is not None:
                        (checkpoint_dir / PRETRAINED_MODEL_DIR / PRESET_SIDECAR).write_bytes(
                            reset_presets.payload
                        )
                    if profile_audit is not None:
                        (checkpoint_dir / PRETRAINED_MODEL_DIR / "training_profile_audit.json").write_text(
                            json.dumps(profile_audit, indent=2) + "\n"
                        )
                    if model_initialization is not None:
                        (checkpoint_dir / PRETRAINED_MODEL_DIR / "model_initialization.json").write_text(
                            json.dumps(model_initialization, indent=2) + "\n"
                        )
                    update_last_checkpoint(checkpoint_dir)

                _run_checkpoint_save_with_retry(checkpoint_dir, save_local_checkpoint_once)

                # Remote logging/upload failures are not local checkpoint failures:
                # do not repeatedly rewrite an already valid checkpoint for them.
                if cfg.save_checkpoint_to_hub:
                    push_checkpoint_to_hub(
                        checkpoint_dir,
                        cfg.policy.repo_id,
                        private=cfg.policy.private,
                    )
                if wandb_logger:
                    wandb_logger.log_policy(checkpoint_dir)
                removed_checkpoints = prune_checkpoints(
                    checkpoint_dir.parent,
                    keep_last=cfg.keep_last_checkpoints,
                    keep_every_n_steps=cfg.keep_checkpoint_every_n_steps,
                )
                if removed_checkpoints:
                    logging.info(
                        "Removed old checkpoints: %s",
                        ", ".join(path.name for path in removed_checkpoints),
                    )

            accelerator.wait_for_everyone()

        if cfg.env and is_env_eval_step:
            if is_main_process:
                step_id = get_step_identifier(step, cfg.steps)
                logging.info(f"Eval policy at step {step}")
                with torch.no_grad(), accelerator.autocast():
                    eval_info = eval_policy_all(
                        envs=eval_env,  # dict[suite][task_id] -> vec_env
                        policy=accelerator.unwrap_model(policy),
                        env_preprocessor=env_preprocessor,
                        env_postprocessor=env_postprocessor,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        n_episodes=cfg.eval.n_episodes,
                        videos_dir=cfg.output_dir / "eval" / f"videos_step_{step_id}",
                        max_episodes_rendered=4,
                        start_seed=cfg.seed,
                        max_parallel_tasks=cfg.env.max_parallel_tasks,
                    )
                # overall metrics (suite-agnostic)
                aggregated = eval_info["overall"]

                # optional: per-suite logging
                for suite, suite_info in eval_info.items():
                    logging.info("Suite %s aggregated: %s", suite, suite_info)

                # meters/tracker
                eval_metrics = {
                    "avg_sum_reward": AverageMeter("∑rwrd", ":.3f"),
                    "pc_success": AverageMeter("success", ":.1f"),
                    "eval_s": AverageMeter("eval_s", ":.3f"),
                }
                eval_tracker = MetricsTracker(
                    cfg.batch_size,
                    dataset.num_frames,
                    dataset.num_episodes,
                    eval_metrics,
                    initial_step=step,
                    accelerator=accelerator,
                )
                eval_tracker.eval_s = aggregated.pop("eval_s")
                eval_tracker.avg_sum_reward = aggregated.pop("avg_sum_reward")
                eval_tracker.pc_success = aggregated.pop("pc_success")
                if wandb_logger:
                    wandb_log_dict = {**eval_tracker.to_dict(), **eval_info}
                    wandb_logger.log_dict(wandb_log_dict, step, mode="eval")
                    wandb_logger.log_video(eval_info["overall"]["video_paths"][0], step, mode="eval")

            accelerator.wait_for_everyone()

    if is_main_process:
        progbar.close()

    if eval_env:
        close_envs(eval_env)

    is_fsdp = accelerator.distributed_type == DistributedType.FSDP
    model_state_dict = accelerator.get_state_dict(policy) if is_fsdp else None
    if is_main_process:
        logging.info("End of training")

        if getattr(active_cfg, "push_to_hub", False):
            unwrapped_model = accelerator.unwrap_model(policy)
            # PEFT only applies when training a policy — reward models use the plain path.
            if not cfg.is_reward_model_training and cfg.policy.use_peft:
                unwrapped_model.push_model_to_hub(cfg, peft_model=unwrapped_model, dataset_meta=dataset.meta)
            else:
                unwrapped_model.push_model_to_hub(cfg, state_dict=model_state_dict, dataset_meta=dataset.meta)
            preprocessor.push_to_hub(active_cfg.repo_id)
            postprocessor.push_to_hub(active_cfg.repo_id)

    if is_main_process and wandb_logger:
        wandb_logger.close()

    # Properly clean up the distributed process group
    accelerator.wait_for_everyone()
    accelerator.end_training()


def _remote_target_in_argv() -> bool:
    """True when the CLI requests a remote HF Jobs run (--job.target=<non-local>)."""
    target = None
    args = sys.argv[1:]
    for i, tok in enumerate(args):
        if tok == "--job.target" and i + 1 < len(args):
            target = args[i + 1]
        elif tok.startswith("--job.target="):
            target = tok.split("=", 1)[1]
    return JobConfig.is_remote_target(target)


def main():
    from lerobot.common.distributed_failure import run_training_cli

    register_third_party_plugins()
    if _remote_target_in_argv():
        # The policy device is resolved on the remote pod, not here, so silence the
        # client-side "Device '...' is not available" warning PreTrainedConfig emits
        # while parsing the config (it fires before train() can dispatch remotely).
        logging.getLogger("lerobot.configs.policies").setLevel(logging.ERROR)
    run_training_cli(train)


if __name__ == "__main__":
    main()

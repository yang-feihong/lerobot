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
import logging
from pprint import pformat

import torch

from lerobot.configs import PreTrainedConfig
from lerobot.configs.rewards import RewardModelConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.transforms import ImageTransforms
from lerobot.utils.constants import ACTION, IMAGENET_STATS, OBS_IMAGES, OBS_PREFIX, OBS_STATE, REWARD

from .dataset_metadata import LeRobotDatasetMetadata
from .episode_split import load_recording_ids, split_episode_indices
from .lerobot_dataset import LeRobotDataset
from .multi_dataset import MultiLeRobotDataset
from .semantic_views import SemanticViewCatalog, load_semantic_views
from .state_history_sampling import resolve_state_history_sampling
from .streaming_dataset import StreamingLeRobotDataset
from .temporal_history import RandomHistorySamplingConfig

HEIGHT_INVARIANT_EE_STATE_KEY = "observation.height_invariant_ee_state"


def semantic_source_split_keys(catalog: SemanticViewCatalog, episode_indices: list[int]) -> dict[int, str]:
    """Return the single physical semantic source represented by each episode."""
    source_by_episode: dict[int, str] = {}
    for episode_index in episode_indices:
        source_groups = {segment.source_group for segment in catalog.segments.get(episode_index, ())}
        if not source_groups:
            raise ValueError(f"semantic-view sidecar has no phase segment for episode {episode_index}")
        if len(source_groups) != 1:
            raise ValueError(
                "semantic train/eval splitting requires one physical source group per episode: "
                f"episode={episode_index}, source_groups={sorted(source_groups)}"
            )
        source_by_episode[episode_index] = next(iter(source_groups))
    return source_by_episode


def resolve_delta_timestamps(
    cfg: PreTrainedConfig | RewardModelConfig, ds_meta: LeRobotDatasetMetadata
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the config.

    Args:
        cfg (PreTrainedConfig | RewardModelConfig): The config to read delta_indices from. Both
            ``PreTrainedConfig`` and concrete ``RewardModelConfig`` subclasses expose the
            ``{observation,action,reward}_delta_indices`` properties used below.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    delta_timestamps = {}
    dataset_fps = float(ds_meta.fps)
    model_fps = float(getattr(cfg, "control_frequency_hz", None) or dataset_fps)
    if model_fps > dataset_fps + 1e-9:
        logging.warning(
            "Policy control frequency %.3f Hz exceeds dataset frequency %.3f Hz. "
            "Training is allowed, but nearest-frame repetition cannot recover missing high-frequency behavior.",
            model_fps,
            dataset_fps,
        )

    def model_steps_to_dataset_timestamps(indices: list[int]) -> list[float]:
        return [round(index * dataset_fps / model_fps) / dataset_fps for index in indices]

    def resolve_history_stride(interval_seconds: float | None, fallback: int, label: str) -> int:
        if interval_seconds is None:
            return fallback
        exact_stride = float(interval_seconds) * dataset_fps
        stride = max(1, round(exact_stride))
        if abs(exact_stride - stride) > 1e-6:
            logging.warning(
                "%s interval %.6fs is not an integer number of %.3fHz dataset frames; "
                "using %d frames (%.6fs).",
                label,
                interval_seconds,
                dataset_fps,
                stride,
                stride / dataset_fps,
            )
        return stride

    mem_vit_enabled = bool(getattr(cfg, "mem_vit_enabled", False))
    mem_vit_num_frames = int(getattr(cfg, "mem_vit_num_frames", 1))
    mem_vit_frame_stride = resolve_history_stride(
        getattr(cfg, "mem_vit_frame_interval_seconds", None),
        int(getattr(cfg, "mem_vit_frame_stride", 1)),
        "MEM image",
    )
    continuous_state = getattr(cfg, "state_action_encoding", "text") == "continuous"
    state_num_frames = int(getattr(cfg, "state_num_frames", 1))
    state_history_frame_stride = resolve_history_stride(
        getattr(cfg, "state_history_frame_interval_seconds", None),
        int(getattr(cfg, "state_history_frame_stride", 1)),
        "continuous state",
    )
    if not bool(getattr(cfg, "io_schema_resolved", False)):
        cfg.mem_vit_frame_stride = mem_vit_frame_stride
        cfg.state_history_frame_stride = state_history_frame_stride

    if mem_vit_enabled:
        mem_vit_delta_indices = [-i * mem_vit_frame_stride for i in reversed(range(mem_vit_num_frames))]
        image_features = getattr(cfg, "image_features", {})
    else:
        mem_vit_delta_indices = None
        image_features = {}
    state_history_delta_indices = (
        [-i * state_history_frame_stride for i in reversed(range(state_num_frames))]
        if continuous_state
        else None
    )

    state_delta_indices = state_history_delta_indices

    for key in ds_meta.features:
        if key == REWARD and cfg.reward_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.reward_delta_indices]
        if key == ACTION and cfg.action_delta_indices is not None:
            target_timestamps = model_steps_to_dataset_timestamps(cfg.action_delta_indices)
            extra_target_timestamps = (
                model_steps_to_dataset_timestamps([int(cfg.chunk_size)])
                if getattr(cfg, "z1_action_representation", "ee_delta") == "ee_delta"
                else []
            )
            from lerobot.policies.pi05.ee_reference_contract import command_memory_enabled, reference_only
            if command_memory_enabled(cfg):
                history_indices = state_history_delta_indices[:-1]
                history_timestamps = (model_steps_to_dataset_timestamps([-1]) if reference_only(cfg)
                                      else [index / dataset_fps for index in history_indices])
                delta_timestamps[key] = history_timestamps + target_timestamps + extra_target_timestamps
            else:
                delta_timestamps[key] = target_timestamps + extra_target_timestamps
        if key == HEIGHT_INVARIANT_EE_STATE_KEY:
            continue
        if state_delta_indices is not None and key == OBS_STATE:
            delta_timestamps[key] = [index / dataset_fps for index in state_delta_indices]
            continue
        if (
            mem_vit_delta_indices is not None
            and key.startswith(OBS_IMAGES)
            and key in ds_meta.camera_keys
            and (not image_features or key in image_features)
        ):
            delta_timestamps[key] = [i / dataset_fps for i in mem_vit_delta_indices]
            continue
        if key.startswith(OBS_PREFIX) and cfg.observation_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.observation_delta_indices]

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps


def resolve_random_history_sampling(
    cfg: PreTrainedConfig | RewardModelConfig,
    ds_meta: LeRobotDatasetMetadata,
    *,
    seed: int,
) -> RandomHistorySamplingConfig | None:
    """Resolve hierarchical MEM image-history sampling shared by both loss splits."""
    if not bool(getattr(cfg, "mem_vit_random_interval_sampling", False)):
        return None

    image_features = cfg.image_features
    keys = tuple(
        key
        for key in ds_meta.camera_keys
        if key.startswith(OBS_IMAGES) and (not image_features or key in image_features)
    )
    return RandomHistorySamplingConfig(
        keys=keys,
        num_frames=int(cfg.mem_vit_num_frames),
        fps=float(ds_meta.fps),
        nominal_interval_seconds=float(cfg.mem_vit_frame_interval_seconds),
        global_interval_std_seconds=float(cfg.mem_vit_global_interval_std_seconds),
        local_interval_std_seconds=float(cfg.mem_vit_local_interval_std_seconds),
        min_interval_seconds=float(cfg.mem_vit_min_interval_seconds),
        max_interval_seconds=float(cfg.mem_vit_max_interval_seconds),
        seed=seed,
    )


def make_dataset(cfg: TrainPipelineConfig) -> LeRobotDataset | MultiLeRobotDataset:
    """Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | MultiLeRobotDataset
    """
    image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )

    if isinstance(cfg.dataset.repo_id, str):
        ds_meta = LeRobotDatasetMetadata(
            cfg.dataset.repo_id, root=cfg.dataset.root, revision=cfg.dataset.revision
        )
        delta_timestamps = resolve_delta_timestamps(cfg.trainable_config, ds_meta)
        random_history_sampling = resolve_random_history_sampling(
            cfg.trainable_config, ds_meta, seed=cfg.seed
        )
        state_history_sampling = resolve_state_history_sampling(cfg.trainable_config, ds_meta, seed=cfg.seed)
        if not cfg.dataset.streaming:
            dataset = LeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                episodes=cfg.dataset.episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                video_backend=cfg.dataset.video_backend,
                return_uint8=True,
                depth_output_unit=cfg.dataset.depth_output_unit,
                tolerance_s=cfg.tolerance_s,
                image_source=cfg.dataset.image_source,
                sim_image_manifest=cfg.dataset.sim_image_manifest,
                sim_image_root=cfg.dataset.sim_image_root,
                mixed_sim_probability=cfg.dataset.mixed_sim_probability,
                image_source_seed=cfg.dataset.image_source_seed,
                random_history_sampling=random_history_sampling,
                state_history_sampling=state_history_sampling,
            )
        else:
            from lerobot.action_supervision import load_action_supervision

            if (ds_meta.info.action_supervision is not None
                    or (cfg.dataset.root is not None and load_action_supervision(cfg.dataset.root))):
                raise ValueError('Expert intervention masks require the existing map-style dataset reader, not streaming')
            if random_history_sampling is not None or state_history_sampling is not None:
                raise ValueError("Random image/state history intervals are not supported by streaming datasets")
            dataset = StreamingLeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                episodes=cfg.dataset.episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                max_num_shards=cfg.num_workers,
                tolerance_s=cfg.tolerance_s,
                return_uint8=True,
            )
    else:
        raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")
        dataset = MultiLeRobotDataset(
            cfg.dataset.repo_id,
            # TODO(aliberts): add proper support for multi dataset
            # delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            video_backend=cfg.dataset.video_backend,
        )
        logging.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: "
            f"{pformat(dataset.repo_id_to_index, indent=2)}"
        )

    if not cfg.dataset.streaming and dataset.reader.action_supervision and cfg.trainable_config.type != 'pi05':
        raise ValueError('Expert intervention supervision currently requires the mask-aware PI05 policy')
    if cfg.dataset.use_imagenet_stats:
        for key in dataset.meta.camera_keys:
            if key in dataset.meta.depth_keys:
                continue  # Exclude depth keys from ImageNet stats
            for stats_type, stats in IMAGENET_STATS.items():
                dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    frame = getattr(cfg.trainable_config, "model_ee_frame", None)
    if frame is not None:
        if cfg.dataset.streaming or not isinstance(cfg.dataset.repo_id, str):
            raise ValueError("EE frame adaptation requires the episode-aware non-streaming reader")
        from .ee_frame_adapter import configure_dataset_ee_frame
        configure_dataset_ee_frame(dataset, frame)
    from lerobot.utils.command_reference import configure_command_reference
    configure_command_reference(dataset, cfg.trainable_config)
    return dataset


def make_train_eval_datasets(
    cfg: TrainPipelineConfig,
) -> tuple[LeRobotDataset | MultiLeRobotDataset, LeRobotDataset | None]:
    """Split immutable recording groups using the shared append-stable hash rule."""
    full_dataset = make_dataset(cfg)

    if cfg.dataset.eval_split == 0.0:
        return full_dataset, None

    base_episodes = (
        full_dataset.episodes if full_dataset.episodes is not None else list(range(full_dataset.num_episodes))
    )

    catalog = (
        load_semantic_views(cfg.dataset.semantic_views_path, task_namespaces=cfg.dataset.semantic_task_namespaces,
                            task_source_groups=cfg.dataset.semantic_task_source_groups)
        if cfg.dataset.semantic_views_path is not None
        else None
    )
    recording_ids = load_recording_ids(full_dataset.root, list(base_episodes), catalog)
    train_episodes, eval_episodes = split_episode_indices(
        episode_indices=list(base_episodes),
        recording_id_by_episode=recording_ids,
        eval_split=cfg.dataset.eval_split,
    )

    if not train_episodes:
        raise ValueError(
            f"eval_split={cfg.dataset.eval_split} leaves 0 training episodes from {len(base_episodes)} total."
        )
    if not eval_episodes:
        raise ValueError(
            "recording_hash_v1 selected no validation recordings; add data or explicitly disable "
            "validation. Existing recording assignments are never forced to the other side."
        )

    if cfg.dataset.semantic_task_namespaces:
        for label, episodes in (("train", train_episodes), ("validation", eval_episodes)):
            present = {segment.phase.split("::", 1)[0]
                       for episode in episodes for segment in catalog.segments[episode]}
            missing = set(cfg.dataset.semantic_task_namespaces) - present
            if missing:
                raise ValueError(f"Task-balanced {label} split is missing tasks: {sorted(missing)}; "
                                 "add recordings, never move recording-hash assignments")

    logging.info(
        f"Train/eval split: {len(train_episodes)} train, {len(eval_episodes)} eval "
        f"(eval_split={cfg.dataset.eval_split}, recording_hash_v1, immutable recording groups)"
    )

    delta_timestamps = resolve_delta_timestamps(cfg.trainable_config, full_dataset.meta)
    random_history_sampling = resolve_random_history_sampling(
        cfg.trainable_config, full_dataset.meta, seed=cfg.seed
    )

    split_image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )

    def make_split_dataset(episodes):
        # Both loss splits share input augmentation and physical-time sampling.
        return LeRobotDataset(
            cfg.dataset.repo_id,
            root=cfg.dataset.root,
            episodes=episodes,
            delta_timestamps=delta_timestamps,
            image_transforms=split_image_transforms,
            revision=cfg.dataset.revision,
            video_backend=cfg.dataset.video_backend,
            return_uint8=True,
            tolerance_s=cfg.tolerance_s,
            image_source=cfg.dataset.image_source,
            sim_image_manifest=cfg.dataset.sim_image_manifest,
            sim_image_root=cfg.dataset.sim_image_root,
            mixed_sim_probability=cfg.dataset.mixed_sim_probability,
            image_source_seed=cfg.dataset.image_source_seed,
            random_history_sampling=random_history_sampling,
            state_history_sampling=resolve_state_history_sampling(
                cfg.trainable_config, full_dataset.meta, seed=cfg.seed
            ),
        )

    train_dataset = make_split_dataset(train_episodes)
    eval_dataset = make_split_dataset(eval_episodes)

    if cfg.dataset.use_imagenet_stats:
        for ds in (train_dataset, eval_dataset):
            for key in ds.meta.camera_keys:
                for stats_type, stats in IMAGENET_STATS.items():
                    ds.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    frame = getattr(cfg.trainable_config, "model_ee_frame", None)
    if frame is not None:
        from .ee_frame_adapter import configure_dataset_ee_frame
        configure_dataset_ee_frame(train_dataset, frame)
        configure_dataset_ee_frame(eval_dataset, frame)
        eval_dataset.meta.stats = train_dataset.meta.stats
    from lerobot.utils.command_reference import configure_command_reference
    configure_command_reference(train_dataset, cfg.trainable_config)
    configure_command_reference(eval_dataset, cfg.trainable_config)
    return train_dataset, eval_dataset

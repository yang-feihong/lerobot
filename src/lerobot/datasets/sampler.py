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
import math
from collections.abc import Iterator

import numpy as np
import torch

logger = logging.getLogger(__name__)


class EpisodeAwareSampler:
    """Sampler over episode frames that stores only per-episode boundaries.

    Logical positions map to frame indices on the fly (O(num_episodes) construction memory)
    instead of materializing a Python list of every frame index.

    Each epoch is shuffled with a `torch.randperm` seeded from `(seed, epoch)`, so the data order
    is a pure function of `(seed, epoch)`: it reproduces on every rank without synchronizing the
    global RNG (no `generator` to sync across distributed ranks), and `state_dict` /
    `load_state_dict` resume a run sample-exactly by regenerating the epoch's permutation and
    continuing from the saved offset. Each call to `__iter__` advances the epoch. During a
    resumed epoch, `__len__` still reports the full length.

    Epoch advancement: `__iter__` eagerly advances the epoch, and `set_epoch` / `load_state_dict`
    set it explicitly. Within a single run callers should rely on exactly one of these mechanisms,
    not both: advancing the epoch by hand *and* letting `__iter__` auto-advance over the same
    iterations would skip or repeat epochs. The training loop drives it purely through `__iter__`
    (via `cycle`); `set_epoch` / `load_state_dict` are used only to (re)position before iteration
    starts (e.g. on resume or in tests).
    """

    def __init__(
        self,
        dataset_from_indices: list[int],
        dataset_to_indices: list[int],
        episode_indices_to_use: list | None = None,
        drop_n_first_frames: int = 0,
        drop_n_last_frames: int = 0,
        shuffle: bool = False,
        seed: int = 0,
        absolute_to_relative_idx: dict[int, int] | None = None,
        priority_frame_indices: list[int] | np.ndarray | None = None,
        priority_fraction: float = 0.0,
        interior_static_frame_indices: list[int] | np.ndarray | None = None,
        terminal_static_frame_indices: list[int] | np.ndarray | None = None,
        interior_static_weight: float = 1.0,
        terminal_static_weight: float = 1.0,
        source_episode_indices: list[list[int]] | None = None,
        source_weights: list[float] | None = None,
        eligible_frame_indices: list[int] | np.ndarray | None = None,
        sampling_group_frame_indices: list[list[int] | np.ndarray] | None = None,
        sampling_group_weights: list[float] | None = None,
        sampling_group_labels: list[str] | None = None,
        sampling_group_frame_weights: list[np.ndarray] | None = None,
        sampling_group_states: list[str] | None = None,
    ):
        """
        Args:
            dataset_from_indices: Start index of each episode in the dataset.
            dataset_to_indices: End index of each episode in the dataset.
            episode_indices_to_use: Episode indices to use; None means all.
            drop_n_first_frames: Frames to drop from the start of each episode.
            drop_n_last_frames: Frames to drop from the end of each episode.
            shuffle: Whether to shuffle the indices.
            seed: Seed the permutation is derived from (together with the epoch).
            priority_frame_indices: Absolute dataset frame indices in the priority pool.
            priority_fraction: Fraction of an epoch drawn from the priority pool.
        """
        if drop_n_first_frames < 0:
            raise ValueError(f"drop_n_first_frames must be >= 0, got {drop_n_first_frames}")
        if drop_n_last_frames < 0:
            raise ValueError(f"drop_n_last_frames must be >= 0, got {drop_n_last_frames}")
        if not 0.0 <= priority_fraction < 1.0:
            raise ValueError(f"priority_fraction must be in [0, 1), got {priority_fraction}")
        if priority_fraction > 0.0 and not shuffle:
            raise ValueError("priority sampling requires shuffle=True")
        if not 0.0 <= interior_static_weight <= 1.0:
            raise ValueError("interior_static_weight must be in [0, 1]")
        if terminal_static_weight <= 0.0:
            raise ValueError("terminal_static_weight must be > 0")
        static_sampling_enabled = (
            interior_static_frame_indices is not None or terminal_static_frame_indices is not None
        )
        if static_sampling_enabled and not shuffle:
            raise ValueError("static-horizon sampling requires shuffle=True")
        if static_sampling_enabled and priority_fraction > 0.0:
            raise ValueError("priority sampling and static-horizon sampling cannot be combined")

        from_indices = np.asarray(dataset_from_indices, dtype=np.int64)
        to_indices = np.asarray(dataset_to_indices, dtype=np.int64)
        if from_indices.shape != to_indices.shape:
            raise ValueError(
                f"dataset_from_indices and dataset_to_indices must have the same length, "
                f"got {len(from_indices)} and {len(to_indices)}"
            )

        used = np.ones(len(from_indices), dtype=bool)
        if episode_indices_to_use is not None:
            used = np.zeros(len(from_indices), dtype=bool)
            used[np.asarray(episode_indices_to_use, dtype=np.int64)] = True

        starts = from_indices + drop_n_first_frames
        lengths = to_indices - drop_n_last_frames - starts
        for episode_idx in np.flatnonzero(used & (lengths <= 0)):
            logger.warning(
                "Episode %d has %d frames but drop_n_first_frames=%d and "
                "drop_n_last_frames=%d removes all frames. Skipping.",
                episode_idx,
                to_indices[episode_idx] - from_indices[episode_idx],
                drop_n_first_frames,
                drop_n_last_frames,
            )
        used &= lengths > 0
        if not used.any():
            raise ValueError(
                "No valid frames remain after applying drop_n_first_frames and drop_n_last_frames. "
                "All episodes were either filtered out or had too few frames."
            )

        self._starts = starts[used]
        self._cum_lengths = np.cumsum(lengths[used])
        self._used_episode_indices = np.flatnonzero(used)
        self._explicit_indices = None
        if eligible_frame_indices is not None:
            eligible = np.unique(np.asarray(eligible_frame_indices, dtype=np.int64))
            if eligible.ndim != 1:
                raise ValueError("eligible_frame_indices must be one-dimensional")
            episode = np.searchsorted(from_indices, eligible, side="right") - 1
            valid_episode = episode >= 0
            safe_episode = np.maximum(episode, 0)
            valid = (
                valid_episode
                & used[safe_episode]
                & (eligible >= starts[safe_episode])
                & (eligible < (to_indices - drop_n_last_frames)[safe_episode])
            )
            self._explicit_indices = eligible[valid]
            if len(self._explicit_indices) == 0:
                raise ValueError("No eligible semantic frames remain in the sampler")
            self._num_frames = len(self._explicit_indices)
        else:
            self._num_frames = int(self._cum_lengths[-1])
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0
        self._start_index = 0
        self._absolute_to_relative = absolute_to_relative_idx
        self.priority_fraction = priority_fraction
        self._priority_positions = self._resolve_priority_positions(priority_frame_indices)
        if priority_fraction > 0.0 and len(self._priority_positions) == 0:
            raise ValueError("priority_fraction is nonzero but no priority frames remain in the sampler")
        self._sampling_weights = None
        if static_sampling_enabled:
            interior_positions = self._resolve_priority_positions(interior_static_frame_indices)
            terminal_positions = self._resolve_priority_positions(terminal_static_frame_indices)
            overlap = np.intersect1d(interior_positions, terminal_positions, assume_unique=True)
            if len(overlap):
                raise ValueError("interior and terminal static frame pools overlap")
            weights = np.ones(self._num_frames, dtype=np.float64)
            weights[interior_positions] = interior_static_weight
            weights[terminal_positions] = terminal_static_weight
            if not np.any(weights > 0.0):
                raise ValueError("static-horizon weights remove every eligible frame")
            self._sampling_weights = weights
        if sampling_group_frame_indices is not None and source_episode_indices is not None:
            raise ValueError("semantic frame-group sampling and episode-source sampling cannot be combined")
        if sampling_group_frame_indices is not None and priority_fraction > 0.0:
            raise ValueError("semantic frame-group sampling and motion-priority sampling cannot be combined")
        self._source_positions = self._resolve_source_positions(source_episode_indices, source_weights)
        self._sampling_group_labels = sampling_group_labels
        self._sampling_group_positions = self._resolve_sampling_group_positions(
            sampling_group_frame_indices, sampling_group_weights
        )
        self._sampling_group_frame_weights = None
        if sampling_group_states is not None:
            if sampling_group_labels is None or len(sampling_group_states) != len(sampling_group_labels):
                raise ValueError("Sampling states require one state per labeled group")
            if any(not isinstance(state, str) or not state for state in sampling_group_states):
                raise ValueError("Sampling states must be nonempty state names")
        if sampling_group_labels is not None:
            if not shuffle:
                raise ValueError("Labeled relation sampling requires shuffle=True")
            if self._explicit_indices is None or len(sampling_group_labels) != len(
                self._sampling_group_positions
            ):
                raise ValueError(
                    "Labeled relation sampling requires explicit eligible frames and one label per group"
                )
            if any(not isinstance(label, str) or not label for label in sampling_group_labels):
                raise ValueError("Relation labels must be nonempty canonical instruction names")
            # Entry lookback intentionally overlaps physical-state pools. Keep
            # their mixture masses; duplicates within a state/intent still fail.
            contexts = list(zip(sampling_group_states, sampling_group_labels, strict=True)) if sampling_group_states is not None else sampling_group_labels
            for label in set(contexts):
                positions = np.concatenate(
                    [
                        pool
                        for pool, name in zip(
                            self._sampling_group_positions, contexts, strict=True
                        )
                        if name == label
                    ]
                )
                if len(np.unique(positions)) != len(positions):
                    raise ValueError("Sampling groups duplicate the same frame/instruction pair")
        if sampling_group_frame_weights is not None:
            if self._explicit_indices is None:
                raise ValueError("Weighted frame groups require explicit eligible frames")
            if len(sampling_group_frame_weights) != len(self._sampling_group_positions):
                raise ValueError("Frame weights must cover every sampling group")
            self._sampling_group_frame_weights = []
            for frames, weights, positions in zip(
                sampling_group_frame_indices,
                sampling_group_frame_weights,
                self._sampling_group_positions,
                strict=True,
            ):
                frames, weights = np.asarray(frames), np.asarray(weights, dtype=np.float64)
                if frames.shape != weights.shape or not np.all(np.diff(frames) > 0):
                    raise ValueError("Weighted relation frames must be unique and sorted")
                selected = weights[np.searchsorted(frames, self._explicit_indices[positions])]
                if not np.all(np.isfinite(selected)) or np.any(selected <= 0):
                    raise ValueError("Relation frame weights must be finite and positive")
                self._sampling_group_frame_weights.append(selected)

    def _resolve_sampling_group_positions(
        self,
        frame_groups: list[list[int] | np.ndarray] | None,
        weights: list[float] | None,
    ) -> list[np.ndarray] | None:
        if frame_groups is None and weights is None:
            self.sampling_group_weights = None
            return None
        if frame_groups is None or weights is None:
            raise ValueError("sampling frame groups and weights must be provided together")
        if len(frame_groups) != len(weights) or not frame_groups:
            raise ValueError("sampling frame groups and weights must have the same nonzero length")
        parsed_weights = np.asarray(weights, dtype=np.float64)
        if np.any(parsed_weights <= 0.0) or not np.all(np.isfinite(parsed_weights)):
            raise ValueError("sampling_group_weights must be finite and strictly positive")
        self.sampling_group_weights = parsed_weights / parsed_weights.sum()
        positions = [self._resolve_priority_positions(group) for group in frame_groups]
        if any(len(group) == 0 for group in positions):
            raise ValueError("every semantic sampling group must contain at least one eligible frame")
        claimed = np.concatenate(positions)
        if self._sampling_group_labels is None and len(np.unique(claimed)) != len(claimed):
            raise ValueError("semantic sampling frame groups overlap")
        if len(np.unique(claimed)) != self._num_frames:
            raise ValueError("semantic sampling frame groups must partition every eligible frame")
        return positions

    def _resolve_source_positions(
        self,
        source_episode_indices: list[list[int]] | None,
        source_weights: list[float] | None,
    ) -> list[np.ndarray] | None:
        if source_episode_indices is None and source_weights is None:
            self.source_weights = None
            return None
        if self._explicit_indices is not None:
            raise ValueError(
                "episode-source sampling cannot be combined with explicit eligible frame indices"
            )
        if source_episode_indices is None or source_weights is None:
            raise ValueError("source_episode_indices and source_weights must be provided together")
        if len(source_episode_indices) != len(source_weights) or len(source_weights) < 2:
            raise ValueError("source episode groups and weights must have the same length of at least two")
        weights = np.asarray(source_weights, dtype=np.float64)
        if np.any(weights <= 0.0) or not np.all(np.isfinite(weights)):
            raise ValueError("source_weights must be finite and strictly positive")
        self.source_weights = weights / weights.sum()

        episode_to_position = {
            int(episode): position for position, episode in enumerate(self._used_episode_indices)
        }
        source_positions: list[np.ndarray] = []
        claimed: set[int] = set()
        eligible_episodes = {int(value) for value in self._used_episode_indices}
        for group in source_episode_indices:
            group_set = {int(episode) for episode in group} & eligible_episodes
            overlap = claimed & group_set
            if overlap:
                raise ValueError(f"source episode groups overlap: {sorted(overlap)[:10]}")
            claimed.update(group_set)
            parts = []
            for episode in group:
                position = episode_to_position.get(int(episode))
                if position is None:
                    continue
                begin = int(self._cum_lengths[position - 1]) if position > 0 else 0
                end = int(self._cum_lengths[position])
                parts.append(np.arange(begin, end, dtype=np.int64))
            if not parts:
                raise ValueError("every source must contain at least one eligible frame")
            source_positions.append(np.concatenate(parts))
        if claimed != eligible_episodes:
            missing = sorted(eligible_episodes - claimed)
            raise ValueError(
                f"source episode groups must partition all eligible episodes; missing={missing[:10]}"
            )
        self._source_priority_positions = [
            np.intersect1d(positions, self._priority_positions, assume_unique=True)
            for positions in source_positions
        ]
        return source_positions

    @staticmethod
    def _weighted_counts(total: int, weights: np.ndarray) -> np.ndarray:
        exact = total * weights
        counts = np.floor(exact).astype(np.int64)
        remainder = total - int(counts.sum())
        if remainder:
            order = np.argsort(-(exact - counts), kind="stable")
            counts[order[:remainder]] += 1
        return counts

    @staticmethod
    def _draw_from_pool(pool: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
        parts = []
        remaining = count
        while remaining > 0:
            take = min(remaining, len(pool))
            parts.append(pool[torch.randperm(len(pool), generator=generator)[:take]])
            remaining -= take
        return torch.cat(parts) if parts else torch.empty(0, dtype=torch.int64)

    def _mixture_order(self, generator: torch.Generator, total: int | None = None) -> torch.Tensor:
        counts = self._weighted_counts(self._num_frames if total is None else total, self.source_weights)
        source_parts = []
        for positions, priority_positions, count in zip(
            self._source_positions, self._source_priority_positions, counts, strict=True
        ):
            if not count:
                continue
            source_pool = torch.from_numpy(positions)
            if self._sampling_weights is not None:
                weights = torch.from_numpy(self._sampling_weights[positions])
                selected = torch.multinomial(
                    weights,
                    int(count),
                    replacement=True,
                    generator=generator,
                )
                source_parts.append(source_pool[selected])
                continue
            priority_count = round(int(count) * self.priority_fraction)
            uniform_count = int(count) - priority_count
            uniform = self._draw_from_pool(source_pool, uniform_count, generator)
            if priority_count:
                source_priority = torch.from_numpy(priority_positions)
                if len(source_priority) == 0:
                    raise ValueError("a weighted dataset source has no motion-priority frames")
                priority = self._draw_from_pool(source_priority, priority_count, generator)
                source_order = torch.cat((uniform, priority))
            else:
                source_order = uniform
            source_parts.append(source_order)
        combined = torch.cat(source_parts)
        return combined[torch.randperm(len(combined), generator=generator)]

    def _sampling_group_order(self, generator: torch.Generator, total: int | None = None) -> torch.Tensor:
        counts = self._weighted_counts(self._num_frames if total is None else total, self.sampling_group_weights)
        parts = []
        for group_index, (pool, count) in enumerate(zip(self._sampling_group_positions, counts, strict=True)):
            if not count:
                continue
            tensor_pool = torch.from_numpy(pool)
            weights = (
                self._sampling_group_frame_weights[group_index]
                if self._sampling_group_frame_weights is not None
                else None
                if self._sampling_weights is None
                else self._sampling_weights[pool]
            )
            if weights is None or (weights[0] > 0 and np.all(weights == weights[0])):
                chosen = self._draw_from_pool(tensor_pool, int(count), generator)
            else:
                selected = torch.multinomial(
                    torch.from_numpy(weights), int(count), replacement=True, generator=generator
                )
                chosen = tensor_pool[selected]
            if self._sampling_group_labels is not None:
                chosen = torch.stack((chosen, torch.full_like(chosen, group_index)), dim=1)
            parts.append(chosen)
        combined = torch.cat(parts)
        return combined[torch.randperm(len(combined), generator=generator)]

    def _resolve_priority_positions(
        self, priority_frame_indices: list[int] | np.ndarray | None
    ) -> np.ndarray:
        if priority_frame_indices is None:
            return np.empty(0, dtype=np.int64)
        absolute = np.unique(np.asarray(priority_frame_indices, dtype=np.int64))
        if absolute.ndim != 1:
            raise ValueError("priority_frame_indices must be one-dimensional")
        if self._explicit_indices is not None:
            positions = np.searchsorted(self._explicit_indices, absolute)
            valid = positions < len(self._explicit_indices)
            safe = np.minimum(positions, len(self._explicit_indices) - 1)
            valid &= self._explicit_indices[safe] == absolute
            return positions[valid].astype(np.int64, copy=False)
        episode_lengths = np.diff(np.concatenate(([0], self._cum_lengths)))
        episode_ends = self._starts + episode_lengths
        episode = np.searchsorted(self._starts, absolute, side="right") - 1
        valid_episode = episode >= 0
        safe_episode = np.maximum(episode, 0)
        valid = valid_episode & (absolute < episode_ends[safe_episode])
        absolute = absolute[valid]
        episode = episode[valid]
        preceding = np.where(episode > 0, self._cum_lengths[episode - 1], 0)
        return (preceding + absolute - self._starts[episode]).astype(np.int64, copy=False)

    @property
    def indices(self) -> list[int]:
        """Materialized frame indices in unshuffled order; O(num_frames), introspection only."""
        return [self._frame_index(k) for k in range(self._num_frames)]

    def fixed_eval_indices(self, max_samples: int = 0, *, seed: int = 0) -> list[int | tuple[int, str]]:
        """Draw a bounded, reproducible evaluation set from this sampler's distribution.

        Reuse training's group quotas, frame weights, source mixture and priority
        pools. Never consume or modify the training sampler's epoch/resume state
        or global RNG. Zero means an epoch-sized evaluation, not natural mixing.
        """
        if max_samples < 0:
            raise ValueError("max_samples must be non-negative")
        total = max_samples or self._num_frames
        generator = torch.Generator().manual_seed(seed)
        if self._sampling_group_positions is not None:
            order = self._sampling_group_order(generator, total)
        elif self._source_positions is not None:
            order = self._mixture_order(generator, total)
        elif self._sampling_weights is not None:
            order = torch.multinomial(
                torch.from_numpy(self._sampling_weights), total, replacement=True, generator=generator
            )
        else:
            priority_count = round(total * self.priority_fraction)
            uniform = self._draw_from_pool(torch.arange(self._num_frames), total-priority_count, generator)
            priority = self._draw_from_pool(torch.from_numpy(self._priority_positions), priority_count, generator)
            combined = torch.cat((uniform, priority))
            order = combined[torch.randperm(total, generator=generator)]
        if self._sampling_group_labels is None:
            return [self._frame_index(int(position)) for position in order]
        return [
            (self._frame_index(int(position)), self._sampling_group_labels[int(group)])
            for position, group in order
        ]

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def state_dict(self) -> dict:
        return {"epoch": self._epoch, "start_index": self._start_index}

    def load_state_dict(self, state: dict) -> None:
        self._epoch = state["epoch"]
        self._start_index = state["start_index"]

    def _epoch_generator(self, epoch: int) -> torch.Generator:
        # Derive a per-epoch seed from (seed, epoch) so the permutation is a pure function of both
        # and reproduces identically on every rank without touching the global RNG.
        epoch_seed = int(np.random.SeedSequence([self.seed, epoch]).generate_state(1, dtype=np.uint64)[0])
        return torch.Generator().manual_seed(epoch_seed)

    def _frame_index(self, position: int) -> int:
        if self._explicit_indices is not None:
            absolute_idx = int(self._explicit_indices[position])
            if self._absolute_to_relative is not None:
                return self._absolute_to_relative[absolute_idx]
            return absolute_idx
        episode = int(np.searchsorted(self._cum_lengths, position, side="right"))
        position_in_episode = position - (int(self._cum_lengths[episode - 1]) if episode > 0 else 0)
        absolute_idx = int(self._starts[episode]) + position_in_episode
        if self._absolute_to_relative is not None:
            return self._absolute_to_relative[absolute_idx]
        return absolute_idx

    def __iter__(self) -> Iterator[int | tuple[int, str]]:
        # Advance epoch state eagerly, not on first consumption of the generator.
        epoch, start = self._epoch, self._start_index
        self._epoch += 1
        self._start_index = 0
        return self._iter_epoch(epoch, start)

    def _iter_epoch(self, epoch: int, start: int) -> Iterator[int | tuple[int, str]]:
        if self.shuffle:
            generator = self._epoch_generator(epoch)
            if self._sampling_group_positions is not None:
                order = self._sampling_group_order(generator)
            elif self._source_positions is not None:
                order = self._mixture_order(generator)
            elif self._sampling_weights is not None:
                order = torch.multinomial(
                    torch.from_numpy(self._sampling_weights),
                    self._num_frames,
                    replacement=True,
                    generator=generator,
                )
            elif self.priority_fraction == 0.0:
                order = torch.randperm(self._num_frames, generator=generator)
            else:
                priority_count = round(self._num_frames * self.priority_fraction)
                uniform_count = self._num_frames - priority_count
                uniform = torch.randperm(self._num_frames, generator=generator)[:uniform_count]
                priority_pool = torch.from_numpy(self._priority_positions)
                priority_parts = []
                remaining = priority_count
                while remaining > 0:
                    take = min(remaining, len(priority_pool))
                    priority_parts.append(
                        priority_pool[torch.randperm(len(priority_pool), generator=generator)[:take]]
                    )
                    remaining -= take
                priority = torch.cat(priority_parts)
                combined = torch.cat((uniform, priority))
                order = combined[torch.randperm(self._num_frames, generator=generator)]
            for k in range(start, self._num_frames):
                if self._sampling_group_labels is None:
                    yield self._frame_index(int(order[k]))
                else:
                    yield self._frame_index(int(order[k, 0])), self._sampling_group_labels[int(order[k, 1])]
        else:
            for k in range(start, self._num_frames):
                yield self._frame_index(k)

    def __len__(self) -> int:
        return self._num_frames


def compute_sampler_state(step: int, num_frames: int, batch_size: int, num_processes: int) -> dict:
    """Map an optimization step to an `EpisodeAwareSampler` state for sample-exact resume.

    Under accelerate's batch sharding, one step consumes `batch_size * num_processes` sampler
    positions and each rank sees `ceil(ceil(num_frames / batch_size) / num_processes)` batches
    per epoch (`even_batches` padding included). The start index provably stays below
    `num_frames`; the `min` is defensive.

    Assumptions (resume is only sample-exact when they hold):
        - `num_processes` and `batch_size` match the run that wrote the checkpoint. Both scale how
          many positions a step consumes, so the epoch/offset are wrong if either changed. The
          caller passes the checkpoint's `num_processes` and `batch_size` and warns on a mismatch.
        - accelerate uses `even_batches=True` (its default). The `ceil(... / num_processes)` term
          mirrors that padding; with `even_batches=False` the per-epoch batch count differs and
          the boundary is off.
    """
    batches_per_epoch = math.ceil(math.ceil(num_frames / batch_size) / num_processes)
    epoch, batches_into_epoch = divmod(step, batches_per_epoch)
    start_index = min(batches_into_epoch * batch_size * num_processes, num_frames)
    return {"epoch": epoch, "start_index": start_index}

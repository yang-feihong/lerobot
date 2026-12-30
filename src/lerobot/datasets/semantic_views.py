"""Instruction-relative semantic views over one physical LeRobot dataset.

The sidecar changes neither parquet nor video data.  It declares which
instructions are meaningful for an episode and whether their action target is
the recorded demonstration or a deterministic hold.  Sampling is hierarchical:
the dataloader first chooses a physical frame, this module chooses one view,
then it chooses one language realization.  Adding paraphrases therefore never
changes a physical sample's probability. Matrix-based training chooses the
state/instruction cell before the physical frame and carries that intent through
the dataloader; legacy frame-only sampling remains available without a matrix.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.data_domains import load_episode_domains
from lerobot.policies.pi05.b2_action_transform import TASK_BLOCKED_KEY
from lerobot.utils.constants import ACTION, OBS_STATE

FORMAT = "lerobot.semantic_views"
VERSION = 1
VALID_STATUS = {"active", "complete", "blocked"}
VALID_ACTION_SUPERVISION = {"demonstrated", "hold"}
EXPLICIT_COMPLETION_SOURCES = {
    "physical_stage_tail", "last_stage_base_motion_end", "final_arm_inactive_tail",
    "final_wholebody_settled_tail",  # Canonical external-placement completion evidence.
    "last_base_motion_ended",  # Simulation adapter's shared base-motion completion rule.
}


@dataclass(frozen=True)
class SemanticView:
    intent_id: str
    canonical_intent: str
    instructions: tuple[str, ...]
    status: str
    action_supervision: str
    weight: float = 1.0
    # For an active view, keep the physical dataset's terminal completion
    # labels only when they describe this exact instruction.
    completion_source: str = "zero"  # Explicit-boundary provenance; recorded is legacy only.
    frame_start: int | None = None
    frame_stop: int | None = None
    completion_frame: int | None = None
    view_kind: str = "primary"
    completion_target_phase: str | None = None


@dataclass(frozen=True)
class SemanticSegment:
    phase: str
    frame_start: int
    frame_stop: int
    source_group: str = "default"


@dataclass(frozen=True)
class SemanticViewCatalog:
    path: Path
    episodes: dict[int, tuple[SemanticView, ...]]
    sha256: str
    action_stride_dataset_frames: int
    semantic_names: tuple[str, ...]
    selected_episodes: tuple[int, ...] | None
    segments: dict[int, tuple[SemanticSegment, ...]]
    recording_ids: dict[int, str] = field(default_factory=dict)
    # Runtime per-split index only; never written into the dataset sidecar.
    static_first_action_frames: frozenset[tuple[int, int]] | None = None
    recorded_complete_frames: frozenset[tuple[int, int]] = frozenset()
    eligible_start_ranges: dict[int, tuple[tuple[int, int], ...]] | None = None
    physical_segments: dict[int, tuple[SemanticSegment, ...]] | None = None
    valid_frame_ranges: dict[int, tuple[tuple[int, int], ...]] | None = None
    episode_lengths: dict[int, int] | None = None
    future_action_frames: int = 0
    episode_domains: dict[int, str] = field(default_factory=dict)
    image_valid_start_frames: dict[int, int] = field(default_factory=dict)
    # Loss-sampling entry ranges; physical stages and completion remain immutable.
    stage_entry_starts: dict[tuple[int, str], int] = field(default_factory=dict)
    action_supervision: dict = field(default_factory=dict)
    minimum_action_span: int = 0
    # Factual context is not a phase assignment. In intervention recordings it
    # can include model history even though phase segments contain experts only.
    context_frame_ranges: dict[int, tuple[tuple[int, int], ...]] = field(default_factory=dict)


def stage_entry_start(poses: np.ndarray, boundary: int, previous_start: int) -> int:
    """Walk backwards to the first 50 cm XY or wrapped 30 degree yaw deviation."""
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 3 or not np.isfinite(poses).all():
        raise ValueError("Stage-entry lookback requires finite [x, y, yaw] poses")
    if not 0 <= previous_start <= boundary < len(poses):
        raise ValueError("Invalid stage-entry lookback bounds")
    delta = poses[previous_start:boundary] - poses[boundary]
    yaw = np.abs(np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2])))
    reached = np.flatnonzero((np.linalg.norm(delta[:, :2], axis=1) >= 0.5) | (yaw >= np.pi / 6))
    return previous_start + int(reached[-1]) if len(reached) else previous_start


def semantic_sampling_start(catalog: SemanticViewCatalog, episode: int, segment: SemanticSegment) -> int:
    return catalog.stage_entry_starts.get((episode, segment.phase), segment.frame_start)


def with_stage_entry_lookback(
    catalog: SemanticViewCatalog, dataset, *, phases: Collection[str] | None = None
) -> SemanticViewCatalog:
    """Extend manipulation entry pools using only the adjacent valid approach."""
    predecessors = {"handle_press": "approach", "external_object_grasp": "object_approach"}
    candidates = []
    physical = catalog.segments if catalog.physical_segments is None else catalog.physical_segments
    for episode in dataset.episodes or range(dataset.meta.total_episodes):
        if episode in catalog.action_supervision:
            # A previous visit cannot lend its phase into a fresh takeover.
            continue
        segments = sorted(physical.get(episode, ()), key=lambda s: s.frame_start)
        for previous, segment in zip(segments, segments[1:], strict=False):
            if phases is not None and segment.phase not in phases:
                continue
            namespace, _, phase = segment.phase.rpartition("::")
            previous_phase = predecessors.get(phase)
            expected = f"{namespace}::{previous_phase}" if namespace else previous_phase
            selected = any(
                (s.phase, s.frame_start, s.frame_stop)
                == (segment.phase, segment.frame_start, segment.frame_stop)
                for s in catalog.segments.get(episode, ())
            )
            if (previous_phase is not None and previous.phase == expected
                    and previous.frame_stop == segment.frame_start and selected):
                start = max(previous.frame_start, catalog.image_valid_start_frames.get(episode, 0))
                if start < segment.frame_start:
                    candidates.append((episode, segment, start))
    if not candidates:
        return catalog
    names = list(dataset.meta.features[OBS_STATE]["names"])
    indices = [names.index(name) for name in ("b2_position_x", "b2_position_y", "b2_yaw")]
    table = dataset.hf_dataset.select_columns([OBS_STATE]).with_format("numpy")
    mapping = dataset.reader._absolute_to_relative_idx
    starts = {}
    for episode, segment, start in candidates:
        offset = int(dataset.meta.episodes[episode]["dataset_from_index"])
        left, right = offset + start, offset + segment.frame_start
        if mapping is not None:
            left, right = mapping[left], mapping[right]
        poses = np.asarray(table[left : right + 1][OBS_STATE])[:, indices]
        starts[episode, segment.phase] = start + stage_entry_start(poses, len(poses) - 1, 0)
    return replace(catalog, stage_entry_starts=starts)


def with_semantic_temporal_filter(catalog: SemanticViewCatalog, dataset) -> SemanticViewCatalog:
    """Index legal input/target windows without requiring unrelated stages or goals."""
    reader = dataset.reader
    random_history = reader._random_history_sampling
    random_keys = set() if random_history is None else set(random_history.keys)
    fixed_offsets = [
        offset
        for key, offsets in (reader.delta_indices or {}).items()
        if key not in random_keys
        for offset in offsets
    ]
    past = max(0, -min(fixed_offsets, default=0))
    future = max(
        0,
        max(
            (
                offset
                for key, offsets in (reader.delta_indices or {}).items()
                if key != ACTION and key not in random_keys
                for offset in offsets
            ),
            default=0,
        ),
    )
    action_future = max(0, max((reader.delta_indices or {}).get(ACTION, [0])))
    if random_history is not None:
        past = max(past, random_history.minimum_span_frames)
    valid_ranges = {}
    eligible = {}
    episode_lengths = {}
    for episode in dataset.episodes or range(dataset.meta.total_episodes):
        row = dataset.meta.episodes[episode]
        length = int(row["dataset_to_index"]) - int(row["dataset_from_index"])
        episode_lengths[episode] = length
        components = []
        physical = catalog.segments if catalog.physical_segments is None else catalog.physical_segments
        context = physical.get(episode, ())
        if episode in catalog.action_supervision:
            if episode not in catalog.context_frame_ranges:
                raise ValueError('Intervention episode is missing explicit physical context ranges')
            context = tuple(SemanticSegment('__context__', start, stop)
                            for start, stop in catalog.context_frame_ranges[episode])
        for segment in sorted(context, key=lambda s: s.frame_start):
            if not 0 <= segment.frame_start < segment.frame_stop <= length:
                raise ValueError(f"semantic segment exceeds physical episode {episode}")
            image_start=catalog.image_valid_start_frames.get(episode,0)
            if not 0<=image_start<length:raise ValueError(f'Invalid image-valid prefix for episode {episode}')
            start=max(segment.frame_start,image_start)
            if start>=segment.frame_stop:continue
            if components and start < components[-1][1]:
                raise ValueError(f"Overlapping physical stage ranges in episode {episode}")
            if components and components[-1][1] == start:
                components[-1] = (components[-1][0], segment.frame_stop)
            else:
                components.append((start, segment.frame_stop))
        valid_ranges[episode] = tuple(components)
        eligible[episode] = tuple(
            (left, right)
            for start, stop in components
            for left, right in [(start + (past if start else 0), stop - (future if stop < length else 0))]
            if left < right
        )
    result = replace(
        catalog,
        eligible_start_ranges=eligible,
        valid_frame_ranges=valid_ranges,
        episode_lengths=episode_lengths,
        future_action_frames=action_future,
    )
    reader.set_valid_frame_ranges(valid_ranges, catalog=result)
    return result


def with_incomplete_static_start_filter(catalog: SemanticViewCatalog, dataset) -> SemanticViewCatalog:
    """Index exact-zero B2 + inactive first actions, independently of future/gripper/reset."""
    names = list(dataset.meta.features[ACTION].get("names") or [])
    required = ("b2_vx", "b2_vy", "b2_omega_z", "arm_teleop_inactive", "task_complete")
    missing = set(required) - set(names)
    if missing:
        raise ValueError(f"Incomplete static-start filtering requires action fields: {sorted(missing)}")
    b2 = [names.index(name) for name in required[:3]]
    inactive = names.index("arm_teleop_inactive")
    complete = names.index("task_complete")
    static_frames = set()
    complete_frames = set()
    columns = dataset.hf_dataset.select_columns(["episode_index", "frame_index", ACTION]).with_format("numpy")
    for batch in columns.iter(batch_size=65_536):
        actions = np.asarray(batch[ACTION])
        episodes = np.asarray(batch["episode_index"])
        frames = np.asarray(batch["frame_index"])
        static = (actions[:, b2] == 0.0).all(axis=1) & (actions[:, inactive] >= 0.5)
        static_frames.update(zip(episodes[static].tolist(), frames[static].tolist(), strict=True))
        done = actions[:, complete] >= 0.5
        complete_frames.update(zip(episodes[done].tolist(), frames[done].tolist(), strict=True))
    return replace(
        catalog,
        static_first_action_frames=frozenset(static_frames),
        recorded_complete_frames=frozenset(complete_frames),
    )


def semantic_view_start_allowed(
    catalog: SemanticViewCatalog, view: SemanticView, episode: int, frame: int
) -> bool:
    """Decide eligibility from this instruction's final first-step supervision."""
    if catalog.eligible_start_ranges is not None and not any(
        start <= frame < stop for start, stop in catalog.eligible_start_ranges.get(episode, ())
    ):
        return False
    complete = (
        view.status == "complete"
        or (view.completion_frame is not None and frame >= view.completion_frame)
        or (
            view.completion_frame is None
            and view.completion_source == "recorded"
            and (episode, frame) in catalog.recorded_complete_frames
        )
    )
    if catalog.valid_frame_ranges is not None:
        component_stop = next(
            stop for start, stop in catalog.valid_frame_ranges[episode] if start <= frame < stop
        )
        last_teacher = (
            frame if complete or view.action_supervision == "hold" else frame + catalog.future_action_frames
        )
        if episode in catalog.action_supervision:
            stop = catalog.action_supervision[episode].stop(frame)
            if stop is None:
                return False
            last_teacher = min(last_teacher, stop - 1)
        if view.completion_frame is not None and not complete:
            last_teacher = min(last_teacher, view.completion_frame - 1)
        if component_stop < catalog.episode_lengths[episode] and last_teacher >= component_stop:
            return False
    if episode in catalog.action_supervision and catalog.action_supervision[episode].stop(frame) is None:
        return False
    if (episode in catalog.action_supervision
            and frame + catalog.minimum_action_span >= catalog.action_supervision[episode].stop(frame)):
        return False
    if catalog.static_first_action_frames is None or complete:
        return True
    return view.action_supervision != "hold" and (episode, frame) not in catalog.static_first_action_frames


def semantic_sample_views(catalog, episode, frame, state_instruction_matrix=None):
    """Shared pre-sampling and materialization eligibility, with schema errors kept explicit."""
    views = tuple(
        view
        for view in catalog.episodes.get(episode, ())
        if view.frame_start is None or view.frame_start <= frame < view.frame_stop
    )
    if state_instruction_matrix:
        states = _sampling_states(catalog, episode, frame, state_instruction_matrix)
        views = tuple(v for v in views if any(
            semantic_view_matches_relation(v, state, state_instruction_matrix) for state in states
        ))
    return tuple(v for v in views if semantic_view_start_allowed(catalog, v, episode, frame))


def load_semantic_views(path: str | Path, *, task_namespaces: list[str] | None = None,
                        task_source_groups: dict[str, list[str]] | None = None) -> SemanticViewCatalog:
    path = Path(path).expanduser().resolve()
    payload_bytes = path.read_bytes()
    payload = json.loads(payload_bytes)
    if payload.get("format") != FORMAT or payload.get("version") != VERSION:
        raise ValueError(f"Unsupported semantic-view sidecar: {path}")
    from lerobot.semantic_tasks import namespace_semantic_payload

    payload = namespace_semantic_payload(payload, [] if task_namespaces is None else task_namespaces,
                                         task_source_groups)
    intents = payload.get("intents")
    episodes = payload.get("episodes")
    if not isinstance(intents, dict) or not isinstance(episodes, dict):
        raise ValueError("semantic-view sidecar requires object-valued intents and episodes")
    parsed: dict[int, tuple[SemanticView, ...]] = {}
    parsed_segments: dict[int, tuple[SemanticSegment, ...]] = {}
    image_starts={}
    for episode_key, episode in episodes.items():
        image_start=episode.get('image_valid_start_frame',0)
        if type(image_start) is not int or image_start<0:raise ValueError(f'Invalid image-valid prefix in episode {episode_key}')
        image_starts[int(episode_key)]=image_start
        views_raw = episode.get("views") if isinstance(episode, dict) else None
        if not isinstance(views_raw, list) or not views_raw:
            raise ValueError(f"episode {episode_key} has no semantic views")
        views: list[SemanticView] = []
        for raw in views_raw:
            intent_id = str(raw.get("intent_id", ""))
            definition = intents.get(intent_id)
            instructions = definition.get("instructions") if isinstance(definition, dict) else None
            status = str(raw.get("status", ""))
            supervision = str(raw.get("action_supervision", ""))
            completion_source = str(raw.get("completion_source", "zero"))
            weight = float(raw.get("weight", 1.0))
            if (
                not isinstance(instructions, list)
                or not instructions
                or not all(isinstance(item, str) and item.strip() for item in instructions)
            ):
                raise ValueError(f"intent {intent_id!r} has no usable instructions")
            if status not in VALID_STATUS or supervision not in VALID_ACTION_SUPERVISION:
                raise ValueError(f"invalid view status/supervision in episode {episode_key}: {raw}")
            if completion_source not in {"zero", "recorded", "unobserved"} | EXPLICIT_COMPLETION_SOURCES or weight <= 0:
                raise ValueError(f"invalid completion source/weight in episode {episode_key}: {raw}")
            if status != "active" and supervision != "hold":
                raise ValueError("complete/blocked views must use deterministic hold supervision")
            if status != "active" and completion_source != "zero":
                raise ValueError("only active views may inherit recorded completion labels")
            frame_start = raw.get("frame_start")
            frame_stop = raw.get("frame_stop")
            completion_frame = raw.get("completion_frame")
            if completion_source=='unobserved' and (completion_frame is not None
                    or not isinstance(raw.get('completion_target_phase'),str) or not raw['completion_target_phase']):
                raise ValueError('Unobserved completion requires an explicit target phase and no completion frame')
            if completion_source in EXPLICIT_COMPLETION_SOURCES and (
                type(completion_frame) is not int or completion_frame < 0
            ):
                raise ValueError(f"{completion_source} requires an explicit completion_frame")
            if (frame_start is None) != (frame_stop is None):
                raise ValueError("frame_start and frame_stop must be configured together")
            if frame_start is not None and not 0 <= int(frame_start) < int(frame_stop):
                raise ValueError(f"invalid view frame range in episode {episode_key}: {raw}")
            views.append(
                SemanticView(
                    intent_id=intent_id,
                    canonical_intent=str(definition.get("canonical_intent", intent_id)),
                    instructions=tuple(item.strip() for item in instructions),
                    status=status,
                    action_supervision=supervision,
                    weight=weight,
                    completion_source=completion_source,
                    frame_start=None if frame_start is None else int(frame_start),
                    frame_stop=None if frame_stop is None else int(frame_stop),
                    completion_frame=None if completion_frame is None else int(completion_frame),
                    view_kind=str(raw.get("view_kind", "primary")),
                    completion_target_phase=raw.get('completion_target_phase'),
                )
            )
        parsed[int(episode_key)] = tuple(views)
        segments_raw = episode.get("segments", [])
        if not isinstance(segments_raw, list):
            raise ValueError(f"episode {episode_key} segments must be a list")
        segments: list[SemanticSegment] = []
        for raw in segments_raw:
            phase = str(raw.get("phase", "")).strip()
            frame_start = int(raw.get("frame_start", -1))
            frame_stop = int(raw.get("frame_stop", -1))
            source_group = str(raw.get("source_group", "default")).strip()
            if not phase or not source_group or not 0 <= frame_start < frame_stop:
                raise ValueError(f"invalid semantic segment in episode {episode_key}: {raw}")
            segments.append(SemanticSegment(phase, frame_start, frame_stop, source_group))
        ordered = sorted(segments, key=lambda item: (item.frame_start, item.frame_stop, item.phase))
        for previous, current in zip(ordered, ordered[1:], strict=False):
            if current.frame_start < previous.frame_stop:
                raise ValueError(f"semantic segments overlap in episode {episode_key}")
        parsed_segments[int(episode_key)] = tuple(ordered)
    stride = int(payload.get("action_stride_dataset_frames", 1))
    if stride < 1:
        raise ValueError("action_stride_dataset_frames must be positive")
    semantic_names = tuple(
        sorted({f"{view.canonical_intent}/{view.status}" for views in parsed.values() for view in views})
    )
    selected_raw = payload.get("selected_episodes")
    selected_episodes = None if selected_raw is None else tuple(int(item) for item in selected_raw)
    if selected_episodes is not None:
        if len(set(selected_episodes)) != len(selected_episodes):
            raise ValueError("selected_episodes contains duplicates")
        if set(selected_episodes) != set(parsed):
            raise ValueError("selected_episodes must exactly match semantic-view episode keys")
    from lerobot.action_supervision import load_action_supervision
    from lerobot.phase_segments import validate_phase_segments

    supervision = load_action_supervision(path.parent.parent)
    physical_segments = None
    context_ranges = {}
    boundaries_path = path.parent / "stage_boundaries.json"
    if boundaries_path.is_file():
        boundaries = json.loads(boundaries_path.read_text())
        physical_segments = {}
        for episode_key, entry in boundaries["episodes"].items():
            if task_namespaces and episode_key not in payload['episodes']:
                continue
            index = int(episode_key)
            if 'phase_segments' in entry and index not in supervision:
                raise ValueError('Expert phase evidence is missing its action-supervision contract')
            if index in supervision:
                exact = validate_phase_segments(entry['phase_segments'], supervision[index])
                def phase_name(phase):
                    return f"{payload['episodes'][episode_key]['task_family']}::{phase}" if task_namespaces else phase
                physical_segments[index] = tuple(SemanticSegment(
                    phase_name(s['phase']), s['frame_start'], s['frame_stop'], s['source_group']) for s in exact)
                expected = set(physical_segments[index])
                if index in parsed and (not parsed_segments[index] or any(s not in expected for s in parsed_segments[index])):
                    raise ValueError('Intervention semantic segments disagree with exact expert phase visits')
                for view in parsed.get(index, ()):
                    start, stop = view.frame_start, view.frame_stop
                    run_stop = None if start is None else supervision[index].stop(start)
                    if (run_stop is None or stop is None or stop > run_stop
                            or view.completion_frame is not None and not start <= view.completion_frame < stop):
                        raise ValueError('Intervention semantic view crosses a model gap or carries completion across visits')
                ranges = entry['context_frame_ranges']
                previous = 0
                for start, stop in ranges:
                    if (type(start) is not int or type(stop) is not int
                            or not 0 <= start < stop <= supervision[index].frames or start < previous):
                        raise ValueError('Invalid intervention physical context range')
                    previous = stop
                if not ranges:
                    raise ValueError('Intervention physical context must not be empty')
                context_ranges[index] = tuple(tuple(pair) for pair in ranges)
                continue
            physical_segments[index] = tuple(
                SemanticSegment(
                    f"{payload['episodes'][episode_key]['task_family']}::{phase}" if task_namespaces else phase,
                    int(definition["frame_start"]),
                    int(definition["frame_stop"]),
                    str(definition["source_group"]),
                )
                for phase, definition in entry["phases"].items()
                # Full-episode entries are goal completion ranges, not an
                # additional physical state overlapping the component stages.
                if definition["selected"] and not phase.startswith("full_episode_")
            )
    if any(index in parsed and (physical_segments is None or index not in physical_segments)
           for index in supervision):
        raise ValueError('Intervention semantics require exact physical phase evidence')
    if any(index not in supervision and any(view.completion_source=='unobserved' for view in views)
           for index,views in parsed.items()):
        raise ValueError('Unobserved expert completion requires action-supervision evidence')

    return SemanticViewCatalog(
        path,
        parsed,
        hashlib.sha256(payload_bytes).hexdigest(),
        stride,
        semantic_names,
        selected_episodes,
        parsed_segments,
        episode_domains=load_episode_domains(path, episodes),
        recording_ids={
            int(key): episode["recording_id"] if "recording_id" in episode else episode["source_path"]
            for key, episode in episodes.items()
            if "recording_id" in episode or "source_path" in episode
        },
        physical_segments=physical_segments,
        image_valid_start_frames=image_starts,
        action_supervision=supervision,
        context_frame_ranges=context_ranges,
    )


def semantic_phase_sampling_groups(
    catalog: SemanticViewCatalog,
    episode_from_indices: list[int],
    selected_episodes: list[int],
    *,
    phases: list[str],
    phase_weights: dict[str, float] | None = None,
    source_weights: dict[str, float] | None = None,
    state_instruction_matrix: dict[str, dict[str, dict[str, str]]] | None = None,
    view_kind_weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[float], list[str]]:
    """Resolve configured semantic segments into absolute frame pools.

    Sampling is hierarchical: phase weights choose a phase.  By default all
    physical sources in that phase form one frame-uniform pool.  Explicit source
    weights split the phase into source groups and control their conditional
    mixture.  This keeps phase composition independent of segment duration and
    avoids materializing phase-specific datasets.
    """
    if not phases:
        raise ValueError("semantic phase sampling requires at least one phase")
    if len(set(phases)) != len(phases):
        raise ValueError("semantic phases contain duplicates")
    phase_weight_map = phase_weights or dict.fromkeys(phases, 1.0)
    if set(phase_weight_map) != set(phases):
        raise ValueError("semantic phase weights must exactly match selected phases")
    if any(not np.isfinite(weight) or weight <= 0.0 for weight in phase_weight_map.values()):
        raise ValueError("semantic phase weights must be finite and positive")
    source_weight_map = source_weights or {}
    if any(not np.isfinite(weight) or weight <= 0.0 for weight in source_weight_map.values()):
        raise ValueError("semantic source weights must be finite and positive")

    pools: dict[tuple[str, str], list[np.ndarray]] = {}
    selected = {int(value) for value in selected_episodes}
    for episode in selected:
        segments = catalog.segments.get(episode, ())
        for segment in segments:
            if segment.phase not in phase_weight_map:
                continue
            offset = int(episode_from_indices[episode])
            frames = np.arange(segment.frame_start, segment.frame_stop, dtype=np.int64)
            frames = np.asarray(
                [
                    frame
                    for frame in frames
                    if any(
                        view.weight
                        * (
                            1.0
                            if state_instruction_matrix
                            else _view_kind_weight(view_kind_weights, view.view_kind)
                        )
                        > 0
                        for view in semantic_sample_views(
                            catalog, episode, int(frame), state_instruction_matrix
                        )
                    )
                ],
                dtype=np.int64,
            )
            if len(frames):
                pools.setdefault((segment.phase, segment.source_group), []).append(offset + frames)
    missing = [phase for phase in phases if not any(key[0] == phase for key in pools)]
    if missing:
        raise ValueError(f"selected semantic phases have no frames: {missing}")
    available_sources = {source for _, source in pools}
    if source_weight_map and set(source_weight_map) != available_sources:
        raise ValueError(
            "semantic source weights must exactly match selected source groups: "
            f"configured={sorted(source_weight_map)} available={sorted(available_sources)}"
        )

    phase_total = float(sum(phase_weight_map.values()))
    groups: list[np.ndarray] = []
    weights: list[float] = []
    names: list[str] = []
    for phase in phases:
        source_names = sorted(source for candidate_phase, source in pools if candidate_phase == phase)
        if not source_weight_map:
            groups.append(
                np.concatenate([part for source in source_names for part in pools[(phase, source)]])
            )
            weights.append(float(phase_weight_map[phase] / phase_total))
            names.append(f"{phase}/*")
            continue
        raw_source_weights = np.asarray(
            [source_weight_map[source] for source in source_names], dtype=np.float64
        )
        raw_source_weights /= raw_source_weights.sum()
        for source, conditional_weight in zip(source_names, raw_source_weights, strict=True):
            groups.append(np.concatenate(pools[(phase, source)]))
            weights.append(float(phase_weight_map[phase] / phase_total * conditional_weight))
            names.append(f"{phase}/{source}")
    eligible = np.unique(np.concatenate(groups))
    if len(eligible) != sum(len(group) for group in groups):
        raise ValueError("selected semantic phase/source groups overlap")
    return eligible, groups, weights, names


def _choice_index(weights: list[float], token: bytes) -> int:
    point = int.from_bytes(token, "big") / float(1 << (8 * len(token))) * sum(weights)
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if point < cumulative:
            return index
    return len(weights) - 1


@dataclass(frozen=True)
class SemanticRelationSampling:
    eligible_frames: np.ndarray
    frame_groups: list[np.ndarray]
    group_weights: list[float]
    states: list[str]
    intents: list[str]
    names: list[str]
    frame_weights: list[np.ndarray]
    episode_from_indices: np.ndarray


def semantic_relation_sampling_groups(
    catalog,
    episode_from_indices,
    selected_episodes,
    *,
    state_instruction_matrix,
    phase_weights=None,
    source_weights=None,
    domain_weights=None,
    instruction_domain_weights=None,
    interior_static_frames=(),
    terminal_static_frames=(),
    interior_static_weight=1.0,
    terminal_static_weight=1.0,
) -> SemanticRelationSampling:
    """Choose a state/instruction cell first, independently of its eligible frame count."""
    phase_weights = phase_weights or dict.fromkeys(state_instruction_matrix, 1.0)
    source_weights = source_weights or {}
    from lerobot.data_domains import (
        effective_domain_weights,
        validate_domain_weights,
        validate_instruction_domain_weights,
    )

    automatic_domains = domain_weights is None
    domain_weights = effective_domain_weights(validate_domain_weights(domain_weights))
    instruction_domain_weights = validate_instruction_domain_weights(
        instruction_domain_weights or {}, domain_weights, state_instruction_matrix,
    )
    enabled_domains = {d: w for d, w in domain_weights.items() if w > 0}
    if set(phase_weights) != set(state_instruction_matrix):
        raise ValueError("State weights must match the configured relation matrix")
    if any(not np.isfinite(w) or w <= 0 for w in (*phase_weights.values(), *source_weights.values())):
        raise ValueError("Relation/source weights must be finite and positive")
    if (
        not 0 <= interior_static_weight <= 1
        or not np.isfinite(terminal_static_weight)
        or terminal_static_weight <= 0
    ):
        raise ValueError("Invalid static-horizon weights")
    interior, terminal = set(interior_static_frames), set(terminal_static_frames)
    pools = {}
    for episode in selected_episodes:
        domain = catalog.episode_domains.get(episode)
        if domain_weights:
            if domain is None:
                raise ValueError(f"Missing recording domain for episode {episode}")
            if domain not in enabled_domains:
                continue
        offset = int(episode_from_indices[episode])
        for segment in catalog.segments.get(episode, ()):
            if segment.phase not in state_instruction_matrix:
                continue
            for view in catalog.episodes.get(episode, ()):
                if view.weight <= 0 or not semantic_view_matches_relation(
                    view, segment, state_instruction_matrix
                ):
                    continue
                start = semantic_sampling_start(catalog, episode, segment)
                if view.frame_start is not None:
                    start = max(start, view.frame_start)
                stop = min(
                    segment.frame_stop, segment.frame_stop if view.frame_stop is None else view.frame_stop
                )
                frames, weights = [], []
                for frame in range(start, stop):
                    if not semantic_view_start_allowed(catalog, view, episode, frame):
                        continue
                    absolute = offset + frame
                    complete = view.status == "complete" or (
                        view.completion_frame is not None and frame >= view.completion_frame
                    )
                    weight = (
                        terminal_static_weight
                        if absolute in terminal
                        else (interior_static_weight if absolute in interior and not complete else 1.0)
                    )
                    if weight > 0:
                        frames.append(absolute)
                        weights.append(weight)
                if frames:
                    key = (
                        segment.phase, view.canonical_intent,
                        domain if domain_weights else "*", segment.source_group,
                    )
                    pools.setdefault(key, []).append(
                        (np.asarray(frames, dtype=np.int64), np.asarray(weights))
                    )
    groups, frame_weights, group_weights, states, intents, names = [], [], [], [], [], []
    if source_weights and set(source_weights) != {source for _, _, _, source in pools}:
        raise ValueError("Source weights must match eligible physical source groups")
    phase_total = sum(
        phase_weights[state] * len(instructions) for state, instructions in state_instruction_matrix.items()
    )
    for state, instructions in state_instruction_matrix.items():
        for intent in instructions:
            domain_masses = {
                d: w for d, w in instruction_domain_weights.get(intent, enabled_domains).items() if w > 0
            } or {"*": 1.0}
            available = [
                (domain, source) for phase, goal, domain, source in pools
                if phase == state and goal == intent
            ]
            if not available:
                raise ValueError(
                    f"Configured state/instruction cell has no eligible samples: {state} x {intent}"
                )
            if automatic_domains and intent not in instruction_domain_weights:
                present = {domain for domain, _ in available}
                domain_masses = {domain: mass for domain, mass in domain_masses.items() if domain in present}
            domain_total = sum(domain_masses.values())
            partitions = []
            for domain, domain_mass in domain_masses.items():
                sources = sorted(source for d, source in available if d == domain)
                if not sources:
                    raise ValueError(
                        f"Configured domain has no eligible samples: {state} x {intent} / {domain}"
                    )
                source_sets = [[source] for source in sources] if source_weights else [sources]
                source_masses = [source_weights[source] for source in sources] if source_weights else [1.0]
                for source_set, mass in zip(source_sets, source_masses, strict=True):
                    partitions.append((
                        domain, source_set,
                        domain_mass / domain_total * mass / sum(source_masses),
                    ))
            for domain, sources_in_group, mass in partitions:
                parts = [part for source in sources_in_group for part in pools[(state, intent, domain, source)]]
                frames = np.concatenate([part[0] for part in parts])
                weights = np.concatenate([part[1] for part in parts])
                order = np.argsort(frames)
                frames, weights = frames[order], weights[order]
                if len(np.unique(frames)) != len(frames):
                    raise ValueError(f"Duplicate supervision in {state} x {intent}")
                groups.append(frames)
                frame_weights.append(weights)
                group_weights.append(phase_weights[state] / phase_total * mass)
                states.append(state)
                intents.append(intent)
                names.append(
                    f"{state}/{intent}/" + (f"{domain}/" if domain_weights else "")
                    + ("+".join(sources_in_group) if source_weights else "*")
                )
    return SemanticRelationSampling(
        np.unique(np.concatenate(groups)),
        groups,
        group_weights,
        states,
        intents,
        names,
        frame_weights,
        np.asarray(episode_from_indices),
    )


def semantic_pair_probabilities(plan, state, intent, absolute_frames):
    result = np.zeros(len(absolute_frames), dtype=np.float64)
    for phase, goal, frames, weights, mass in zip(
        plan.states, plan.intents, plan.frame_groups, plan.frame_weights, plan.group_weights, strict=True
    ):
        if (phase, goal) != (state, intent):
            continue
        positions = np.searchsorted(frames, absolute_frames)
        safe = np.minimum(positions, len(frames) - 1)
        present = (positions < len(frames)) & (frames[safe] == absolute_frames)
        result[present] += mass * weights[safe[present]] / weights.sum()
    return result


def _complete_fraction(catalog, episode, view, frames, horizon):
    if view.status == 'complete':
        return np.ones(len(frames))
    if view.completion_frame is None:
        return np.zeros(len(frames))
    stride = catalog.action_stride_dataset_frames
    first = np.maximum(0, (view.completion_frame - frames + stride - 1) // stride)
    length = np.full(len(frames), horizon)
    if episode in catalog.action_supervision:
        stops = np.asarray([catalog.action_supervision[episode].stop(int(frame)) for frame in frames])
        if view.frame_stop is not None:
            stops = np.minimum(stops, view.frame_stop)
        length = np.minimum(length, (stops - frames + stride - 1) // stride)
    return 1.0 - np.minimum(first, length) / np.maximum(length, 1)


def _relation_status_priors(catalog, plan, horizon):
    result = {"task_complete": 0.0, "task_blocked": 0.0}
    known_complete_mass = 0.0
    for intent, frames, weights, mass in zip(
        plan.intents, plan.frame_groups, plan.frame_weights, plan.group_weights, strict=True
    ):
        episodes = np.searchsorted(plan.episode_from_indices, frames, side="right") - 1
        for episode in np.unique(episodes):
            selected = episodes == episode
            local = frames[selected] - plan.episode_from_indices[episode]
            probabilities = mass * weights[selected] / weights.sum()
            covered = np.zeros(len(local), dtype=np.int64)
            for view in catalog.episodes[int(episode)]:
                if view.canonical_intent != intent:
                    continue
                mask = (
                    np.ones(len(local), dtype=bool)
                    if view.frame_start is None
                    else (local >= view.frame_start) & (local < view.frame_stop)
                )
                covered += mask
                if view.completion_source != 'unobserved':
                    fraction = _complete_fraction(catalog, int(episode), view, local[mask], horizon)
                    result['task_complete'] += float(np.dot(probabilities[mask], fraction))
                    known_complete_mass += float(probabilities[mask].sum())
                if view.status == "blocked":
                    result["task_blocked"] += float(probabilities[mask].sum())
            if not np.all(covered == 1):
                raise ValueError(
                    "Relation sampling plan must identify exactly one view per frame/instruction"
                )
    result['task_complete'] /= max(known_complete_mass, 1e-12)
    return result


def _view_kind_weight(view_kind_weights: dict[str, float] | None, view_kind: str) -> float:
    """Resolve one view-kind weight without silently enabling omitted kinds.

    An empty mapping means that no filtering was requested and preserves the
    catalog weights.  Once a mapping is supplied, it is an allowlist: omitted
    kinds are disabled.  This makes a configuration such as {"primary": 1.0}
    mean exactly primary-only.
    """
    if not view_kind_weights:
        return 1.0
    return float(view_kind_weights.get(view_kind, 0.0))


def _sampling_states(catalog, episode, frame, matrix):
    return tuple(
        segment for segment in catalog.segments.get(episode, ())
        if segment.phase in matrix
        and semantic_sampling_start(catalog, episode, segment) <= frame < segment.frame_stop
    )


def semantic_state_for_frame(
    catalog: SemanticViewCatalog,
    episode: int,
    frame: int,
    state_instruction_matrix: dict[str, dict[str, dict[str, str]]],
    *,
    intent: str | None = None,
) -> SemanticSegment:
    """Prefer the physical state; resolve borrowed entries by their sampled intent."""
    matches = [
        segment
        for segment in catalog.segments.get(episode, ())
        if segment.phase in state_instruction_matrix and segment.frame_start <= frame < segment.frame_stop
        and (intent is None or intent in state_instruction_matrix[segment.phase])
    ]
    if not matches:
        matches = [segment for segment in _sampling_states(
            catalog, episode, frame, state_instruction_matrix
        ) if intent is None or intent in state_instruction_matrix[segment.phase]]
    if len(matches) != 1:
        raise ValueError(
            "semantic state-instruction matrix requires exactly one configured state at "
            f"episode={episode}, frame={frame}; matches={[item.phase for item in matches]}"
        )
    return matches[0]


def semantic_view_matches_relation(
    view: SemanticView,
    state: SemanticSegment,
    state_instruction_matrix: dict[str, dict[str, dict[str, str]]],
) -> bool:
    """Match a concrete view against an explicit state-instruction cell."""
    relation = state_instruction_matrix[state.phase].get(view.canonical_intent)
    if relation is None:
        return False
    requested_boundary = relation["completion_boundary"]
    from lerobot.semantic_tasks import completion_boundary_matches
    completion_matches=completion_boundary_matches(requested_boundary,state.frame_start,state.frame_stop,
        view.completion_frame,source=view.completion_source,target_phase=view.completion_target_phase,state=state.phase)
    return (
        view.status == relation["status"]
        and view.action_supervision == relation["action_supervision"]
        and completion_matches
    )


def _hold_action(action: torch.Tensor) -> torch.Tensor:
    if action.ndim != 2 or action.shape[-1] != 25:
        raise ValueError(f"semantic hold expects one 25D action chunk, got {tuple(action.shape)}")
    held = action.clone()
    held[:, :3] = 0.0
    held[:, 3] = 1.0
    held[:, 4] = 0.0
    # Hold each EE source independently; choosing recorded supervision must not
    # silently substitute the downstream joint-control target at completion.
    held[:, 5:14] = action[0, 5:14]
    held[:, 14] = action[0, 14]
    held[:, 16:25] = action[0, 16:25]
    return held


def _hold_action_tail(action: torch.Tensor, start: int) -> torch.Tensor:
    """Replace the post-completion suffix by a hold at the final active target."""
    if not 0 < start < action.shape[0]:
        return action
    result = action.clone()
    anchor = action[start - 1]
    result[start:, :3] = 0.0
    result[start:, 3] = 1.0
    result[start:, 4] = 0.0
    result[start:, 5:14] = anchor[5:14]
    result[start:, 14] = anchor[14]
    result[start:, 16:25] = anchor[16:25]
    return result


def apply_semantic_views_to_batch(
    batch: dict[str, Any],
    catalog: SemanticViewCatalog,
    *,
    step: int,
    seed: int,
    randomize: bool,
    view_kind_weights: dict[str, float] | None = None,
    state_instruction_matrix: dict[str, dict[str, dict[str, str]]] | None = None,
    action_history_length: int = 0,
) -> dict[str, int]:
    """Materialize one deterministic semantic view for each physical sample."""
    episode_values = torch.as_tensor(batch["episode_index"]).reshape(-1).tolist()
    frame_values = torch.as_tensor(batch["frame_index"]).reshape(-1).tolist()
    sample_values = torch.as_tensor(batch.get("index", range(len(episode_values)))).reshape(-1).tolist()
    actions = batch.get(ACTION)
    if not isinstance(actions, torch.Tensor) or actions.ndim != 3:
        raise ValueError("semantic views require a batched temporal action tensor")
    if not 0 <= action_history_length < actions.shape[1]:
        raise ValueError("Invalid action-history prefix length")
    # History is a factual input. Never apply counterfactual goal/hold labels
    # to it, and start future supervision's clock at the actual current frame.
    actions = actions[:, action_history_length:]
    tasks = list(batch.get("task", [""] * len(episode_values)))
    sampled_intents = batch.pop("semantic_sampling_intent", None)
    blocked = torch.zeros(actions.shape[:2], dtype=actions.dtype, device=actions.device)
    from lerobot.action_supervision import MASK_KEY, COMPLETION_MASK_KEY
    complete_excluded = torch.zeros_like(batch[ACTION][..., 15], dtype=torch.bool)
    target_excluded = batch.get(MASK_KEY, torch.zeros_like(complete_excluded)).clone()
    counts = {"active": 0, "complete": 0, "blocked": 0, "hold": 0}
    semantic_names: list[str] = []
    for row, (episode, frame, sample) in enumerate(
        zip(episode_values, frame_values, sample_values, strict=True)
    ):
        views = semantic_sample_views(catalog, int(episode), int(frame), state_instruction_matrix)
        if not views:
            raise ValueError(
                "semantic-view sidecar has no enabled state-instruction relation for "
                f"episode={int(episode)}, frame={int(frame)}"
            )
        views = tuple(
            view
            for view in views
            if sampled_intents is None or view.canonical_intent == sampled_intents[row]
        )
        if not views:
            raise ValueError(
                f"Sampler selected an excluded incomplete static start: episode={episode}, frame={frame}"
            )
        digest = hashlib.blake2b(
            f"{seed}:{step}:{int(sample)}:{int(episode)}".encode(), digest_size=16
        ).digest()
        weights = (
            [view.weight for view in views]
            if state_instruction_matrix
            else [view.weight * _view_kind_weight(view_kind_weights, view.view_kind) for view in views]
        )
        if any(weight < 0 for weight in weights) or not any(weight > 0 for weight in weights):
            raise ValueError(f"semantic view weights disable every view for episode={episode} frame={frame}")
        view_index = (
            next(index for index, weight in enumerate(weights) if weight > 0)
            if not randomize
            else _choice_index(weights, digest[:8])
        )
        view = views[view_index]
        if view.completion_source == 'unobserved':
            complete_excluded[row, action_history_length:] = True
        if int(episode) in catalog.action_supervision:
            target_frames = int(frame) + torch.arange(actions.shape[1], device=actions.device) * catalog.action_stride_dataset_frames
            target_excluded[row, action_history_length:] |= target_frames >= view.frame_stop
        semantic_names.append(f"{view.canonical_intent}/{view.status}")
        language_index = 0 if not randomize else int.from_bytes(digest[8:], "big") % len(view.instructions)
        tasks[row] = view.instructions[language_index]
        if view.action_supervision == "hold":
            actions[row] = _hold_action(actions[row])
            counts["hold"] += 1
        if view.status == "complete":
            actions[row, :, 15] = 1.0
        elif view.completion_frame is not None:
            action_frames = (
                int(frame)
                + torch.arange(actions.shape[1], device=actions.device) * catalog.action_stride_dataset_frames
            )
            completion_mask = action_frames >= view.completion_frame
            actions[row, :, 15] = completion_mask.to(actions.dtype)
            first_complete = torch.nonzero(completion_mask, as_tuple=False)
            if len(first_complete):
                first_complete_index = int(first_complete[0])
                actions[row] = (
                    _hold_action(actions[row])
                    if first_complete_index == 0
                    else _hold_action_tail(actions[row], first_complete_index)
                )
        elif view.completion_source != "recorded":
            actions[row, :, 15] = 0.0
        if view.status == "blocked":
            blocked[row] = 1.0
        counts[view.status] += 1
    batch["task"] = tasks
    batch[TASK_BLOCKED_KEY] = blocked
    batch["semantic_view_name"] = semantic_names
    if catalog.action_supervision:
        batch[MASK_KEY] = target_excluded
        batch[COMPLETION_MASK_KEY] = complete_excluded
    return counts


def semantic_status_priors(
    catalog: SemanticViewCatalog,
    episode_lengths: dict[int, int],
    *,
    action_horizon: int = 1,
    view_kind_weights: dict[str, float] | None = None,
    state_instruction_matrix: dict[str, dict[str, dict[str, str]]] | None = None,
    phases: list[str] | None = None,
    phase_weights: dict[str, float] | None = None,
    source_weights: dict[str, float] | None = None,
    relation_sampling: SemanticRelationSampling | None = None,
) -> dict[str, float]:
    """Return expected per-action-element status priors under view sampling."""
    if action_horizon < 1:
        raise ValueError("action_horizon must be positive")
    if relation_sampling is not None:
        return _relation_status_priors(catalog, relation_sampling, action_horizon)
    group_expected: dict[tuple[str, str], dict[str, float]] = {}
    group_frames: dict[tuple[str, str], int] = {}
    group_complete_mass: dict[tuple[str, str], float] = {}
    for episode, length in episode_lengths.items():
        if phases:
            segments = [segment for segment in catalog.segments.get(episode, ()) if segment.phase in phases]
            frame_groups = [
                (frame, (segment.phase, segment.source_group))
                for segment in segments
                for frame in range(segment.frame_start, segment.frame_stop)
            ]
        else:
            frame_groups = [(frame, ("__all__", "__all__")) for frame in range(length)]
        for frame, group in frame_groups:
            views = [
                view
                for view in catalog.episodes.get(episode, ())
                if view.frame_start is None or view.frame_start <= frame < view.frame_stop
            ]
            if state_instruction_matrix:
                state = semantic_state_for_frame(
                    catalog,
                    episode,
                    frame,
                    state_instruction_matrix,
                )
                views = [
                    view
                    for view in views
                    if semantic_view_matches_relation(view, state, state_instruction_matrix)
                ]
                weights = [view.weight for view in views]
            else:
                weights = [
                    view.weight * _view_kind_weight(view_kind_weights, view.view_kind) for view in views
                ]
            allowed = [
                (view, weight)
                for view, weight in zip(views, weights, strict=True)
                if semantic_view_start_allowed(catalog, view, episode, frame)
            ]
            if not allowed:
                continue
            views, weights = zip(*allowed, strict=True)
            total = sum(weights)
            if total <= 0:
                raise ValueError(f"no enabled semantic view for episode={episode} frame={frame}")
            complete_mass = 0.0
            known_mass = 0.0
            for view, weight in zip(views, weights, strict=True):
                if view.completion_source == 'unobserved':
                    continue
                positive_fraction = _complete_fraction(catalog, episode, view, np.asarray([frame]), action_horizon)[0]
                complete_mass += weight * positive_fraction
                known_mass += weight
            accumulator = group_expected.setdefault(group, {"task_complete": 0.0, "task_blocked": 0.0})
            accumulator["task_complete"] += complete_mass / total
            group_complete_mass[group] = group_complete_mass.get(group, 0.0) + known_mass / total
            accumulator["task_blocked"] += (
                sum(weight for view, weight in zip(views, weights, strict=True) if view.status == "blocked")
                / total
            )
            group_frames[group] = group_frames.get(group, 0) + 1
    if not group_frames:
        raise ValueError("semantic status priors require at least one physical frame")
    if not phases:
        frames = group_frames[("__all__", "__all__")]
        return {name: value / max(group_complete_mass[("__all__", "__all__")] if name=='task_complete' else frames, 1e-12)
                for name, value in group_expected[("__all__", "__all__")].items()}

    configured_phase_weights = phase_weights or dict.fromkeys(phases, 1.0)
    phase_total = float(sum(configured_phase_weights.values()))
    available_sources = {group[1] for group in group_frames}
    if source_weights and set(source_weights) != available_sources:
        raise ValueError(
            "semantic source weights must exactly match selected source groups: "
            f"configured={sorted(source_weights)} available={sorted(available_sources)}"
        )
    result = {"task_complete": 0.0, "task_blocked": 0.0}
    known_complete_mass = 0.0
    for phase in phases:
        groups = [group for group in group_frames if group[0] == phase]
        if source_weights:
            raw_source_weights = np.asarray([source_weights[group[1]] for group in groups], dtype=np.float64)
        else:
            raw_source_weights = np.asarray([group_frames[group] for group in groups], dtype=np.float64)
        raw_source_weights /= raw_source_weights.sum()
        for group, conditional_weight in zip(groups, raw_source_weights, strict=True):
            group_weight = configured_phase_weights[phase] / phase_total * conditional_weight
            for name in result:
                result[name] += group_weight * group_expected[group][name] / group_frames[group]
            known_complete_mass += group_weight * group_complete_mass[group] / group_frames[group]
    result['task_complete'] /= max(known_complete_mass, 1e-12)
    return result

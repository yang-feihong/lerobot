"""Dependency-free expert-action contract, independent of physical/context validity.

Ordinary demonstrations need no sidecar. Marked intervention data must have one;
absence must never silently turn model actions into demonstration targets.
"""

import json
from dataclasses import dataclass
from pathlib import Path

CONTRACT = "lerobot.action_supervision.v1"
SIDECAR = "meta/action_supervision.json"
MASK_KEY = "action_supervision_is_pad"
COMPLETION_MASK_KEY = "task_complete_is_pad"


@dataclass(frozen=True)
class ActionSupervision:
    frames: int
    ranges: tuple[tuple[int, int], ...]

    def stop(self, frame: int) -> int | None:
        return next((stop for start, stop in self.ranges if start <= frame < stop), None)


def validate_entry(entry: dict) -> ActionSupervision:
    frames = entry["frames"]
    if (type(frames) is not int or frames <= 0
            or not isinstance(entry["recording_id"], str) or not entry["recording_id"]):
        raise ValueError("Invalid action-supervision recording/length")
    ranges = []
    previous = 0
    for pair in entry["expert_ranges"]:
        if (len(pair) != 2 or any(type(x) is not int for x in pair)
                or not 0 <= pair[0] < pair[1] <= frames or pair[0] < previous):
            raise ValueError("Invalid/overlapping expert-action ranges")
        ranges.append(tuple(pair))
        previous = pair[1]
    if 'ownership' in entry:
        sources = [None] * frames
        for run in entry['ownership']:
            start, stop, source = run['frame_start'], run['frame_stop'], run['source']
            if (type(start) is not int or type(stop) is not int or source not in {'expert', 'model'}
                    or not 0 <= start < stop <= frames or any(s is not None for s in sources[start:stop])):
                raise ValueError('Invalid/overlapping control ownership')
            sources[start:stop] = [source] * (stop-start)
        if None in sources:
            raise ValueError('Control ownership does not cover the episode')
        handoffs = entry['handoff_frames']
        if any(type(frame) is not int or not 0 <= frame < frames for frame in handoffs):
            raise ValueError('Invalid handoff exclusion')
        actual = {frame for start,stop in ranges for frame in range(start,stop)}
        expected = {frame for frame,source in enumerate(sources) if source == 'expert'} - set(handoffs)
        if actual != expected:
            raise ValueError('Expert ranges disagree with source/handoff evidence')
    return ActionSupervision(frames, tuple(ranges))


def load_action_supervision(root: str | Path) -> dict[int, ActionSupervision]:
    root = Path(root)
    path = root / SIDECAR
    info_path = root / "meta/info.json"
    if not info_path.exists() and not path.exists():
        return {}  # Standalone semantic documents have no physical dataset.
    info = json.loads(info_path.read_text())
    marker = info.get("action_supervision")
    if marker is not None and marker != CONTRACT:
        raise ValueError("Unsupported action-supervision contract")
    if not path.exists():
        manifest = root / "diagnostics/conversion_manifest.json"
        marked_rows = (manifest.is_file() and any(row.get('action_supervision') is not None
            for row in json.loads(manifest.read_text())['bags'].values() if row.get('status') == 'done'))
        if marker is not None or marked_rows:
            raise ValueError("Marked intervention dataset is missing action supervision")
        return {}
    value = json.loads(path.read_text())
    if value["contract"] != CONTRACT:
        raise ValueError("Unsupported action-supervision sidecar")
    result = {}
    identities = set()
    for episode, entry in value["episodes"].items():
        index = int(episode)
        if str(index) != episode or not 0 <= index < info["total_episodes"]:
            raise ValueError("Invalid action-supervision episode index")
        if entry["recording_id"] in identities:
            raise ValueError("Duplicate action-supervision recording")
        identities.add(entry["recording_id"])
        result[index] = validate_entry(entry)
    # A mixed release may contain ordinary demonstrations. The explicit marker
    # on every intervention manifest row prevents a partially lost sidecar.
    manifest = root / "diagnostics/conversion_manifest.json"
    if manifest.is_file():
        rows = json.loads(manifest.read_text())["bags"]
        for key, row in rows.items():
            if row.get("status") != "done":
                continue
            index = int(row["episode_index"])
            marked = row.get("action_supervision")
            if marked is not None and (marked != CONTRACT or index not in result):
                raise ValueError("Intervention recording lost its action-supervision ranges")
            if index in result:
                entry = value["episodes"][str(index)]
                if entry["recording_id"] != key or ("num_frames" in row and row["num_frames"] != entry["frames"]):
                    raise ValueError("Action supervision disagrees with recording identity/length")
    return result

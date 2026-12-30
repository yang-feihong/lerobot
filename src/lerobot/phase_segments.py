"""Exact expert phase membership, distinct from context and completion scopes.

Repeated phases and backwards transitions are intentional. A model interval
breaks a visit even when the next expert has the same phase name.
"""

from lerobot.action_supervision import ActionSupervision

CONTRACT = 'lerobot.expert_phase_visits.v1'


def validate_phase_segments(segments: list[dict], supervision: ActionSupervision) -> tuple[dict, ...]:
    if not isinstance(segments, list):
        raise ValueError("Expert phase segments must be a list")
    previous = 0
    identifiers = set()
    covered = []
    for segment in segments:
        start, stop = segment["frame_start"], segment["frame_stop"]
        phase, source = segment["phase"], segment["source_group"]
        identifier, run = segment["segment_id"], segment["expert_run_id"]
        if (type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= supervision.frames or start < previous
                or not isinstance(phase, str) or not phase or phase in {"model", "handoff_hold"}
                or not isinstance(source, str) or not source
                or not isinstance(identifier, str) or not identifier or identifier in identifiers
                or type(run) is not int or not 0 <= run < len(supervision.ranges)):
            raise ValueError("Invalid/overlapping expert phase segment")
        left, right = supervision.ranges[run]
        if not left <= start < stop <= right:
            raise ValueError("Phase segment crosses a model/handoff interval or expert visit")
        identifiers.add(identifier)
        identifiers.add(identifier)
        if 'completion_frame' in segment:
            completion, source = segment['completion_frame'], segment['completion_source']
            if type(segment['selected']) is not bool:
                raise ValueError('Expert phase validity must be explicit')
            if completion is None:
                if source != 'unobserved':
                    raise ValueError('Missing expert completion requires unobserved evidence')
            elif (type(completion) is not int or not start < completion < stop
                    or not segment['selected'] or source == 'unobserved'
                    or segment['completion_end_evidence'] not in {'expert_phase_transition','episode_terminal'}):
                raise ValueError('Invalid expert visit completion evidence')
        if covered and start == covered[-1][1]:
            covered[-1][1] = stop
        else:
            covered.append([start, stop])
        previous = stop
    expected = []
    for start, stop in supervision.ranges:
        if expected and start == expected[-1][1]:
            expected[-1][1] = stop
        else:
            expected.append([start, stop])
    if covered != expected:
        raise ValueError("Expert phase segments do not exactly cover eligible expert commands")
    return tuple(segments)


def phase_frame_ranges(segments: list[dict] | tuple[dict, ...], phase: str) -> list[list[int]]:
    """Membership only: never infer a continuous min/max phase envelope."""
    return [[segment["frame_start"], segment["frame_stop"]]
            for segment in segments if segment["phase"] == phase]

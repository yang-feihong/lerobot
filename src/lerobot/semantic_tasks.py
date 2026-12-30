"""Dependency-free task identity and task-balanced semantic preset compilation.

Namespaces are sampling/metric identities, never extra model inputs. Physical
boundaries, completion evidence and natural-language instructions stay intact.
"""

import math
import re


def completion_boundary_matches(requested, start, stop, completion, *, source='zero', target_phase=None, state=None):
    """One matrix interpreter for planning and runtime, including missing truth.

    An interrupted correction can still condition on its own/future goal, but
    cannot assert a completion time. Its target phase declares that relation;
    the complete channel itself remains masked.
    """
    if source=='unobserved':
        if (completion is not None or not isinstance(target_phase,str) or not target_phase
                or not isinstance(state,str) or not state):
            raise ValueError('Unobserved completion requires an explicit target phase and no completion frame')
        same=target_phase.rsplit('::',1)[-1]==state.rsplit('::',1)[-1]
        if requested in {'goal_end','state_end'}:
            return same
        if requested=='future_goal_end':
            return not same
        if requested=='none':
            return True
    elif requested=='none':
        return completion is None
    elif requested=='state_end':
        return completion==stop
    elif requested=='goal_end':
        return completion is not None and start<completion<=stop
    elif requested=='future_goal_end':
        return completion is not None and completion>stop
    raise ValueError(f'Unsupported completion boundary: {requested}')


def validate_task_namespaces(names):
    if (not isinstance(names, list)
            or any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names)
            or len(names) != len(set(names))):
        raise ValueError("semantic_task_namespaces must be distinct non-empty task identifiers")


def validate_task_matrix(names, matrix, source_groups=None):
    validate_task_namespaces(names)
    validate_task_source_groups(names, {} if source_groups is None else source_groups)
    if names:
        if not matrix or {state.split("::", 1)[0] for state in matrix} != set(names):
            raise ValueError("Task namespaces must exactly match the namespaced matrix states")
        for state, row in matrix.items():
            task, separator, phase = state.partition("::")
            if not separator or not phase or "::" in phase:
                raise ValueError("Task matrix states require task::state identities")
            if any(not intent.startswith(task + "::") or not intent[len(task) + 2:]
                   or "::" in intent[len(task) + 2:] for intent in row):
                raise ValueError("Task matrix instructions must use the same task namespace as their state")


def validate_task_source_groups(names, mapping):
    """An explicit run declaration, not a heuristic based on source/phase names."""
    if not isinstance(mapping, dict):
        raise ValueError("Task source groups must be an object")
    if not mapping:
        return {}
    if not names or set(mapping) != set(names):
        raise ValueError("Task source groups must exactly cover the configured task namespaces")
    lookup = {}
    for task, groups in mapping.items():
        if (not isinstance(groups, list) or not groups
                or any(not isinstance(group, str) or not group.strip() for group in groups)):
            raise ValueError("Each task requires a non-empty list of source groups")
        for group in groups:
            if group in lookup:
                raise ValueError(f"Ambiguous or duplicate task source group: {group}")
            lookup[group] = task
    return lookup


def compile_task_preset(groups, presets):
    """Encode P(task) P(cell|task) using the existing weighted-cell sampler."""
    if not isinstance(groups, dict) or not groups:
        raise ValueError("task_groups must be a non-empty object")
    names = list(groups)
    validate_task_namespaces(names)
    matrix, weights = {}, {}
    for task, group in groups.items():
        if not isinstance(group, dict) or set(group) != {"weight", "training_preset"}:
            raise ValueError("Each task group requires exactly weight and training_preset")
        weight = group["weight"]
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Task weights must be finite and positive")
        reference = group["training_preset"]
        if reference not in presets or "task_groups" in presets[reference]:
            raise ValueError("Task groups must reference existing single-task presets, not nested mixtures")
        definition = presets[reference]
        if definition.get("domain_weights") is not None:
            raise ValueError("Set joint domain overrides explicitly using namespaced instruction_domain_weights")
        denominator = sum(definition["state_weights"][state] * len(row)
                          for state, row in definition["state_instruction_matrix"].items())
        for state, row in definition["state_instruction_matrix"].items():
            key = f"{task}::{state}"
            weights[key] = weight * definition["state_weights"][state] / denominator
            matrix[key] = {f"{task}::{intent}": dict(relation) for intent, relation in row.items()}
    return {"state_weights": weights, "state_instruction_matrix": matrix,
            "task_namespaces": names}


def namespace_semantic_payload(payload, names, source_groups=None):
    """Project explicitly labeled episodes without rewriting the stored sidecar."""
    validate_task_namespaces(names)
    lookup = validate_task_source_groups(names, {} if source_groups is None else source_groups)
    if not names:
        return payload
    episodes, intents = {}, {}
    for key, episode in payload["episodes"].items():
        task = episode.get("task_family")
        if lookup:
            groups = {segment.get('source_group', 'default') for segment in episode.get('segments', [])}
            if not groups or groups - set(lookup):
                raise ValueError(f"Episode {key} has missing or undeclared task source groups: {sorted(groups)}")
            assigned = {lookup[group] for group in groups}
            if len(assigned) != 1:
                raise ValueError(f"Episode {key} crosses configured task families: {sorted(assigned)}")
            resolved = assigned.pop()
            if task is not None and task != resolved:
                raise ValueError(f"Episode {key} task_family conflicts with explicit source-group declaration")
            task = resolved
        if task not in names:
            raise ValueError(f"Episode {key} requires an explicit configured task_family; got {task!r}")
        views = []
        for view in episode["views"]:
            original = view["intent_id"]
            identifier = f"{task}::{original}"
            definition = payload["intents"][original]
            canonical = definition.get("canonical_intent", original)
            if "::" in canonical:
                raise ValueError("Stored canonical intents must not already contain task namespaces")
            intents[identifier] = {**definition, "canonical_intent": f"{task}::{canonical}"}
            views.append({**view, "intent_id": identifier})
        segments = []
        for segment in episode.get("segments", []):
            if "::" in segment["phase"]:
                raise ValueError("Stored physical stages must not already contain task namespaces")
            segments.append({**segment, "phase": f"{task}::{segment['phase']}"})
        episodes[key] = {**episode, "task_family": task, "views": views, "segments": segments}
    return {**payload, "episodes": episodes, "intents": intents}

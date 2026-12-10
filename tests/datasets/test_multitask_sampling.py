import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import torch

from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.datasets.semantic_views import (
    apply_semantic_views_to_batch, load_semantic_views, semantic_relation_sampling_groups,
)
from lerobot.semantic_tasks import (
    compile_task_preset, namespace_semantic_payload, validate_task_matrix, validate_task_source_groups,
)

PRESETS = json.loads((Path(__file__).resolve().parents[2] /
                     'training_plan/semantic_training_presets.json').read_text())['presets']
GROUPS = PRESETS['four_task_balanced']['task_groups']


def joint_fixture(tmp_path):
    payload = dict(format='lerobot.semantic_views', version=1, intents={}, episodes={})
    offsets, stops = [], []
    offset = 0
    for task_index, (task, group) in enumerate(GROUPS.items()):
        matrix = PRESETS[group['training_preset']]['state_instruction_matrix']
        for domain_index, domain in enumerate(('simulation', 'real')):
            ep = len(payload['episodes'])
            # Very different lengths must not leak into task/cell/domain masses.
            length = 15 * (task_index + 1) * (domain_index + 1)
            end = len(matrix) * length
            entry = dict(task_family=task, data_domain=domain, source_path=f'/recording/{ep}',
                         segments=[], views=[])
            for index, (state, row) in enumerate(matrix.items()):
                start, stop = index * length, (index + 1) * length
                entry['segments'].append(dict(phase=state, frame_start=start, frame_stop=stop,
                                              source_group='same_source_group'))
                for intent, relation in row.items():
                    identifier = f'{ep}:{state}:{intent}'
                    completion = end - 2 if relation['completion_boundary'] == 'future_goal_end' else stop - 2
                    payload['intents'][identifier] = dict(canonical_intent=intent,
                        instructions=[f'{task} natural instruction', 'paraphrase'])
                    entry['views'].append(dict(intent_id=identifier, frame_start=start, frame_stop=stop,
                        completion_frame=completion, completion_source='physical_stage_tail',
                        status=relation['status'], action_supervision=relation['action_supervision']))
            payload['episodes'][str(ep)] = entry
            offsets.append(offset); offset += end; stops.append(offset)
    path = tmp_path/'semantic_views.json'
    path.write_text(json.dumps(payload))
    definition = compile_task_preset(GROUPS, PRESETS)
    catalog = load_semantic_views(path, task_namespaces=definition['task_namespaces'])
    return payload, definition, catalog, offsets, stops


def test_real_sampler_preserves_task_cell_and_domain_marginals(tmp_path):
    _, definition, catalog, offsets, stops = joint_fixture(tmp_path)
    plan = semantic_relation_sampling_groups(catalog, offsets, list(range(len(offsets))),
        state_instruction_matrix=definition['state_instruction_matrix'],
        phase_weights=definition['state_weights'])
    tasks, cells, domains = Counter(), Counter(), Counter()
    for state, intent, name, mass, frames in zip(plan.states, plan.intents, plan.names,
            plan.group_weights, plan.frame_groups, strict=True):
        task = state.split('::')[0]
        domain = name.split('/')[2]
        tasks[task] += mass; cells[task, state, intent] += mass; domains[task, domain] += mass
        for frame in frames:
            ep = max(i for i, start in enumerate(offsets) if start <= frame)
            assert catalog.segments[ep][0].phase.startswith(task + '::')
            assert catalog.episode_domains[ep] == domain
    assert tasks == pytest.approx(dict.fromkeys(GROUPS, .25))
    for task, group in GROUPS.items():
        count = sum(map(len, PRESETS[group['training_preset']]['state_instruction_matrix'].values()))
        assert [mass for (t, _, _), mass in cells.items() if t == task] == pytest.approx([.25/count]*count)
        assert domains[task, 'simulation'] == pytest.approx(.25*.75)
        assert domains[task, 'real'] == pytest.approx(.25*.25)
    sampler = EpisodeAwareSampler(offsets, stops, seed=3, shuffle=True,
        eligible_frame_indices=plan.eligible_frames, sampling_group_frame_indices=plan.frame_groups,
        sampling_group_weights=plan.group_weights, sampling_group_labels=plan.intents,
        sampling_group_frame_weights=plan.frame_weights)
    samples = list(sampler)
    sampler.load_state_dict({'epoch': 0, 'start_index': 13})
    assert list(sampler) == samples[13:]


def test_projection_preserves_bytes_language_completion_and_recording_identity(tmp_path):
    payload, definition, catalog, _, _ = joint_fixture(tmp_path)
    assert catalog.sha256 == hashlib.sha256(catalog.path.read_bytes()).hexdigest()
    for ep, views in catalog.episodes.items():
        raw = payload['episodes'][str(ep)]
        assert catalog.recording_ids[ep] == raw['source_path']
        for view, original in zip(views, raw['views'], strict=True):
            assert view.completion_frame == original['completion_frame']
            assert view.instructions == tuple(payload['intents'][original['intent_id']]['instructions'])
    before = copy.deepcopy(payload)
    projected = namespace_semantic_payload(payload, definition['task_namespaces'])
    assert payload == before and projected != payload
    assert namespace_semantic_payload(payload, []) is payload


def test_physical_temporal_ranges_share_task_namespace_without_rewriting_boundaries(tmp_path):
    payload, definition, catalog, _, _ = joint_fixture(tmp_path)
    boundaries = {'episodes': {ep: {'phases': {
        segment['phase']: {**segment, 'selected': True}
        for segment in entry['segments']}} for ep, entry in payload['episodes'].items()}}
    path = tmp_path/'stage_boundaries.json'; path.write_text(json.dumps(boundaries))
    before = path.read_bytes()
    projected = load_semantic_views(catalog.path, task_namespaces=definition['task_namespaces'])
    for episode, segments in projected.physical_segments.items():
        assert segments == projected.segments[episode]
    assert path.read_bytes() == before


def untagged_fixture(tmp_path):
    payload, definition, catalog, offsets, stops = joint_fixture(tmp_path)
    mapping = {task: [f'accepted_{task}'] for task in GROUPS}
    for entry in payload['episodes'].values():
        task = entry.pop('task_family')
        for segment in entry['segments']:
            segment['source_group'] = mapping[task][0]
    catalog.path.write_text(json.dumps(payload))
    return payload, definition, catalog.path, offsets, mapping


def test_explicit_source_groups_bind_accepted_untagged_data_without_rewriting_it(tmp_path):
    payload, definition, path, offsets, mapping = untagged_fixture(tmp_path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match='task_family'):
        load_semantic_views(path, task_namespaces=definition['task_namespaces'])
    catalog = load_semantic_views(path, task_namespaces=definition['task_namespaces'],
                                  task_source_groups=mapping)
    plan = semantic_relation_sampling_groups(catalog, offsets, list(range(len(offsets))),
        state_instruction_matrix=definition['state_instruction_matrix'], phase_weights=definition['state_weights'])
    mass = Counter()
    for state, weight in zip(plan.states, plan.group_weights, strict=True):
        mass[state.split('::')[0]] += weight
    assert mass == pytest.approx(dict.fromkeys(GROUPS, .25))
    assert catalog.sha256 == hashlib.sha256(before).hexdigest()
    assert path.read_bytes() == before
    assert all('task_family' not in entry for entry in json.loads(path.read_bytes())['episodes'].values())


@pytest.mark.parametrize('change', ['ambiguous', 'unknown', 'cross_task', 'conflicting_label'])
def test_explicit_source_mapping_rejects_ambiguous_or_uncovered_identity(tmp_path, change):
    payload, definition, path, offsets, mapping = untagged_fixture(tmp_path)
    if change == 'ambiguous':
        mapping['pull_door'].append(mapping['push_door'][0])
    elif change == 'unknown':
        payload['episodes']['0']['segments'][0]['source_group'] = 'undeclared'
    elif change == 'cross_task':
        payload['episodes']['0']['segments'][0]['source_group'] = mapping['pull_door'][0]
    else:
        payload['episodes']['0']['task_family'] = 'pull_door'
    with pytest.raises(ValueError):
        namespace_semantic_payload(payload, definition['task_namespaces'], mapping)


def test_source_mapping_cannot_enable_tasks_without_namespaces():
    with pytest.raises(ValueError, match='exactly cover'):
        validate_task_source_groups([], {'push_door': ['source']})


def test_materialization_keeps_reference_history_and_instruction_relative_completion(tmp_path):
    _, definition, catalog, _, _ = joint_fixture(tmp_path)
    # Push approach ends at 15; stage goal completes at 13, full command at 43.
    for intent, expected in [('goal_approach', [0., 1., 1.]), ('full_episode_command', [0., 0., 0.])]:
        actions = torch.ones(1, 4, 25)
        history = actions[:, :1].clone()
        batch = dict(action=actions, episode_index=torch.tensor([0]), frame_index=torch.tensor([12]),
                     semantic_sampling_intent=[f'push_door::{intent}'])
        apply_semantic_views_to_batch(batch, catalog, step=0, seed=0, randomize=False,
            state_instruction_matrix=definition['state_instruction_matrix'], action_history_length=1)
        assert torch.equal(batch['action'][:, :1], history)
        assert batch['action'][0, 1:, 15].tolist() == expected
        assert batch['task'] == ['push_door natural instruction']


@pytest.mark.parametrize('task', [None, 'unknown'])
def test_missing_or_unknown_task_identity_is_rejected(tmp_path, task):
    payload, definition, _, _, _ = joint_fixture(tmp_path)
    payload['episodes']['0']['task_family'] = task
    with pytest.raises(ValueError, match='task_family'):
        namespace_semantic_payload(payload, definition['task_namespaces'])


def test_missing_task_or_cell_cannot_silently_change_task_weights(tmp_path):
    _, definition, catalog, offsets, _ = joint_fixture(tmp_path)
    with pytest.raises(ValueError, match='no eligible samples'):
        semantic_relation_sampling_groups(catalog, offsets, [0, 1],
            state_instruction_matrix=definition['state_instruction_matrix'],
            phase_weights=definition['state_weights'])


@pytest.mark.parametrize('weight', [0, -1, True, float('nan'), float('inf')])
def test_invalid_task_weights_rejected(weight):
    groups = copy.deepcopy(GROUPS); groups['push_door']['weight'] = weight
    with pytest.raises(ValueError, match='Task weights'):
        compile_task_preset(groups, PRESETS)


def test_custom_task_weights_and_no_nested_mixtures():
    groups = copy.deepcopy(GROUPS); groups['push_door']['weight'] = 3
    result = compile_task_preset(groups, PRESETS)
    validate_task_matrix(result['task_namespaces'], result['state_instruction_matrix'])
    mass = Counter()
    for state, row in result['state_instruction_matrix'].items():
        mass[state.split('::')[0]] += result['state_weights'][state] * len(row)
    assert mass == pytest.approx(dict(push_door=3, pull_door=1, bin_grasp=1, external_grasp=1))
    groups['push_door']['training_preset'] = 'four_task_balanced'
    with pytest.raises(ValueError, match='not nested'):
        compile_task_preset(groups, PRESETS)

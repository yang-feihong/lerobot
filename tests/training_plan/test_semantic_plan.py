import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "training_plan/semantic_plan.py"
PRESETS_PATH = REPO_ROOT / "training_plan/semantic_training_presets.json"
JOBS_PATH = REPO_ROOT / "training_plan/training_jobs.json"
OBJECT_GRASP_JOBS_PATH = REPO_ROOT / "training_plan/object_grasp_training_jobs.json"
ALL_SCENES_SIMULATION_JOBS_PATH = REPO_ROOT / "training_plan/all_scenes_simulation_fork_jobs.json"
SPEC = importlib.util.spec_from_file_location("semantic_plan", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
semantic_plan = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(semantic_plan)


def test_four_task_preset_resolves_through_formal_plan_and_request(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "training_plan"))
    from resolve_dataset import request_for_job
    jobs = {"format": "lerobot.training_jobs", "version": 1, "jobs": {
        "joint": {"data_recipe": "joint_manipulation", "training_preset": "four_task_balanced",
                  "resources": {"node": "f", "gpu_ids": [0, 1], "main_process_port": 29999}}}}
    path = tmp_path / "jobs.json"; path.write_text(json.dumps(jobs))
    plan = semantic_plan.load_plan(PRESETS_PATH, path)
    request = request_for_job(plan, 'joint')
    assert request['task_namespaces'] == ['push_door', 'pull_door', 'bin_grasp', 'external_grasp']
    assert sum(map(len, request['state_instruction_matrix'].values())) == 14
    weights = request['state_weights']; matrix = request['state_instruction_matrix']
    for task in request['task_namespaces']:
        assert sum(weight * len(matrix[state]) for state, weight in weights.items()
                   if state.startswith(task + '::')) == pytest.approx(1.)


def test_five_task_preset_balances_tasks_and_six_pull_cells(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "training_plan"))
    from resolve_dataset import request_for_job

    jobs = {"format": "lerobot.training_jobs", "version": 1, "jobs": {
        "joint": {"data_recipe": "all_real_tasks", "training_preset": "five_task_balanced",
                  "domain_weights": {"real": 1},
                  "resources": {"node": "f", "gpu_ids": list(range(8)), "main_process_port": 29999}}}}
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps(jobs))
    plan = semantic_plan.load_plan(PRESETS_PATH, path)
    request = request_for_job(plan, "joint")
    counts = {"push_door": 6, "pull_door": 6, "bin_grasp": 1,
              "external_grasp": 4, "external_placement": 1}
    assert set(request["task_namespaces"]) == set(counts)
    matrix, weights = request["state_instruction_matrix"], request["state_weights"]
    for task, count in counts.items():
        cells = [weights[state] for state, row in matrix.items()
                 if state.startswith(task + "::") for _ in row]
        assert len(cells) == count
        assert cells == pytest.approx([1 / count] * count)
        assert sum(cells) / sum(weights[s] * len(row) for s, row in matrix.items()) == pytest.approx(0.2)
    pull = {s.removeprefix("pull_door::"): {
        intent.removeprefix("pull_door::"): relation for intent, relation in row.items()}
        for s, row in matrix.items() if s.startswith("pull_door::")}
    push = {s.removeprefix("push_door::"): {
        intent.removeprefix("push_door::"): relation for intent, relation in row.items()}
        for s, row in matrix.items() if s.startswith("push_door::")}
    assert pull == push
    assert semantic_plan.domain_weights(plan, "joint") == {"real": 1}


def test_five_task_resume_job_explicitly_maps_full_pull_and_placement(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "src"))
    from lerobot.semantic_tasks import namespace_semantic_payload

    jobs = REPO_ROOT / "training_plan/all_real_five_task_200k_250k_jobs.json"
    plan = semantic_plan.load_plan(PRESETS_PATH, jobs)
    task = next(iter(json.loads(jobs.read_text())["jobs"]))
    groups = semantic_plan.task_source_groups(plan, task)
    names = semantic_plan.task_namespaces(plan, task)
    assert "full_pull_door_episode" in groups["pull_door"]
    assert groups["external_placement"] == ["external_object_placement"]
    episodes = {}
    expected = {}
    for family, sources in groups.items():
        for source in sources:
            key = str(len(episodes))
            expected[key] = family
            episodes[key] = {"segments": [{"phase": "sample", "source_group": source}], "views": []}
    projected = namespace_semantic_payload({"episodes": episodes, "intents": {}}, names, groups)
    assert {k: v["task_family"] for k, v in projected["episodes"].items()} == expected


def test_initialization_statistics_do_not_change_dataset_request(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / 'training_plan'))
    from resolve_dataset import request_for_job
    payload = json.loads(JOBS_PATH.read_text())
    task_id = next(iter(payload['jobs']))
    path = tmp_path / 'jobs.json'
    path.write_text(json.dumps(payload))
    before = request_for_job(semantic_plan.load_plan(PRESETS_PATH, path), task_id)
    payload['jobs'][task_id]['initialization_stats_path'] = '/run/pi05_transformed_action_stats.json'
    path.write_text(json.dumps(payload))
    assert request_for_job(semantic_plan.load_plan(PRESETS_PATH, path), task_id) == before
    payload['jobs'][task_id]['initialization_stats_path'] = 'relative.json'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='absolute container path'):
        semantic_plan.load_plan(PRESETS_PATH, path)


def test_inline_release_validation_does_not_require_a_preset_registry():
    payload = {"tasks": {"release": {"state_weights": {"approach": 1}, "state_instruction_matrix": {}}},
               "training_profile": {"memory_mode": "full_mem"}}
    assert semantic_plan.domain_weights(payload, "release") is None


def test_default_domain_policy_accepts_mixed_and_single_domain_cells(tmp_path):
    from copy import deepcopy

    path = _sidecar(tmp_path)
    data = json.loads(path.read_text())
    data['episodes']['0']['data_domain'] = 'simulation'
    data['episodes']['1'] = deepcopy(data['episodes']['0'])
    data['episodes']['1']['data_domain'] = 'real'
    data['episodes']['1']['views'] = data['episodes']['1']['views'][:1]
    path.write_text(json.dumps(data))
    relation = {'status': 'active', 'action_supervision': 'demonstrated', 'completion_boundary': 'goal_end'}
    payload = {'tasks': {'test': {'state_weights': {'approach': 1},
        'state_instruction_matrix': {'approach': {'goal_approach': relation, 'goal_open': relation}}}},
        'training_profile': {'memory_mode': 'full_mem'}}
    assert semantic_plan.validate_sidecar(payload, 'test', path)['episodes'] == 2
    payload['tasks']['test']['domain_weights'] = {'simulation': 3, 'real': 1}
    with pytest.raises(ValueError, match='Domain real has no sidecar coverage'):
        semantic_plan.validate_sidecar(payload, 'test', path)


def test_domain_policy_is_independent_of_matrix_and_can_be_overridden(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "training_plan"))
    from resolve_dataset import request_for_job

    presets = json.loads(PRESETS_PATH.read_text())
    presets["presets"]["three_stage_joint"]["domain_weights"] = {"simulation": 3, "real": 1}
    jobs = {"format": "lerobot.training_jobs", "version": 1, "jobs": {
        "mixed": {"data_recipe": "all_push_door", "training_preset": "three_stage_joint",
                  "resources": {"node": "f", "gpu_ids": [0], "main_process_port": 29999}}
    }}
    pp, jp = tmp_path / "presets.json", tmp_path / "jobs.json"
    pp.write_text(json.dumps(presets)); jp.write_text(json.dumps(jobs))
    plan = semantic_plan.load_plan(pp, jp)
    assert semantic_plan.domain_weights(plan, "mixed") == {"simulation": 3, "real": 1}
    original_matrix = semantic_plan.selected_matrix(plan, "mixed")
    original_request = request_for_job(plan, "mixed")
    jobs["jobs"]["mixed"]["domain_weights"] = {"real": 1}
    jp.write_text(json.dumps(jobs)); plan = semantic_plan.load_plan(pp, jp)
    assert semantic_plan.domain_weights(plan, "mixed") == {"real": 1}
    assert semantic_plan.selected_matrix(plan, "mixed") == original_matrix
    assert request_for_job(plan, "mixed") == original_request


def test_instruction_domain_override_is_explicit_and_does_not_rewrite_matrix_or_release(tmp_path):
    from copy import deepcopy

    plan = semantic_plan.load_plan(PRESETS_PATH, JOBS_PATH)
    task = "staff1_joint_full_mem"
    matrix = deepcopy(semantic_plan.selected_matrix(plan, task))
    plan["tasks"][task]["domain_weights"] = {"simulation": 3, "real": 1}
    plan["tasks"][task]["instruction_domain_weights"] = {"goal_open": {"simulation": 1}}
    assert semantic_plan.instruction_domain_weights(plan, task) == {"goal_open": {"simulation": 1}}
    assert semantic_plan.selected_matrix(plan, task) == matrix
    path = _sidecar(tmp_path)
    data = json.loads(path.read_text())
    data["episodes"]["0"]["data_domain"] = "simulation"
    path.write_text(json.dumps(data))
    plan["tasks"][task].pop("training_preset")
    plan["tasks"][task]["state_weights"] = {"approach": 1}
    plan["tasks"][task]["state_instruction_matrix"] = {
        "approach": {"goal_approach": {"status": "active", "action_supervision": "demonstrated",
                                      "completion_boundary": "goal_end"},
                     "goal_open": {"status": "active", "action_supervision": "demonstrated",
                                   "completion_boundary": "goal_end"}}}
    data["episodes"]["1"] = deepcopy(data["episodes"]["0"])
    data["episodes"]["1"]["data_domain"] = "real"
    data["episodes"]["1"]["views"] = data["episodes"]["1"]["views"][:1]
    path.write_text(json.dumps(data))
    assert semantic_plan.validate_sidecar(plan, task, path)["episodes"] == 2
    plan["tasks"][task]["instruction_domain_weights"] = {}
    with pytest.raises(ValueError, match="Domain real has no sidecar coverage"):
        semantic_plan.validate_sidecar(plan, task, path)


def _sidecar(tmp_path: Path, intent: str = "goal_approach") -> Path:
    path = tmp_path / "semantic_views.json"
    path.write_text(
        json.dumps(
            {
                "format": "lerobot.semantic_views",
                "version": 1,
                "intents": {
                    "ep0:primary": {
                        "canonical_intent": intent,
                        "instructions": ["Approach the door."],
                    },
                    "ep0:other": {
                        "canonical_intent": "goal_open",
                        "instructions": ["Open the door."],
                    },
                },
                "episodes": {
                    "0": {
                        "data_domain": "real",
                        "segments": [
                            {
                                "phase": "approach",
                                "frame_start": 0,
                                "frame_stop": 10,
                                "source_group": "full_episode",
                            }
                        ],
                        "views": [
                            {
                                "intent_id": "ep0:primary",
                                "frame_start": 0,
                                "frame_stop": 10,
                                "completion_frame": 10,
                                "status": "active",
                                "action_supervision": "demonstrated",
                                "view_kind": "primary",
                            },
                            {
                                "intent_id": "ep0:other",
                                "frame_start": 0,
                                "frame_stop": 10,
                                "completion_frame": 10,
                                "status": "active",
                                "action_supervision": "demonstrated",
                                "view_kind": "compatible_goal",
                            },
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_stage1_contract_is_explicit_and_validates_sidecar(tmp_path):
    matrix = semantic_plan.load_plan(PRESETS_PATH, JOBS_PATH)
    task = semantic_plan.resolve_task(matrix, "all_scenes_stage1_full_mem")
    assert task["training_preset"] == "stage1_only"
    assert task["train_steps"] == 100_000
    assert task["memory_mode"] == "full_mem"
    assert semantic_plan.state_weights(matrix, "all_scenes_stage1_full_mem") == {"approach": 1.0}
    assert semantic_plan.selected_matrix(matrix, "all_scenes_stage1_full_mem") == {
        "approach": {
            "goal_approach": {
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_boundary": "goal_end",
            }
        }
    }
    assert semantic_plan.validate_sidecar(
        matrix,
        "all_scenes_stage1_full_mem",
        _sidecar(tmp_path),
    ) == {"episodes": 1, "segments": 1, "frames": 10}


def test_all_maintained_jobs_share_one_runtime_profile():
    for path in (REPO_ROOT / "training_plan").glob("*jobs.json"):
        plan = semantic_plan.load_plan(PRESETS_PATH, path)
        for task_id, raw in plan["tasks"].items():
            assert "memory_mode" not in raw
            assert semantic_plan.resolve_task(plan, task_id)["memory_mode"] == "full_mem"


def test_per_task_memory_drift_is_rejected(tmp_path):
    payload = json.loads(JOBS_PATH.read_text())
    next(iter(payload["jobs"].values()))["memory_mode"] = "image_mem"
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Per-task memory_mode"):
        semantic_plan.load_plan(PRESETS_PATH, path)


def test_all_scenes_goal_mixed_adds_full_command_and_preserves_eight_gpu_run():
    plan = semantic_plan.load_plan(PRESETS_PATH, REPO_ROOT / "training_plan/all_scenes_goal_mixed_jobs.json")
    task_id = "all_scenes_goal_mixed_full_mem"
    task = semantic_plan.resolve_task(plan, task_id)
    assert task["dataset_family"] == "all_scenes_simulation"
    assert task["memory_mode"] == "full_mem"
    assert task["training_preset"] == "three_goal_plus_full"
    assert task["semantic_views_file"] == "semantic_views.json"
    assert task["train_steps"] == 100_000
    assert task["resources"] == {
        "node": "f",
        "gpu_ids": list(range(8)),
        "main_process_port": 29500,
    }
    matrix = semantic_plan.selected_matrix(plan, task_id)
    assert len(matrix) == 3 and sum(map(len, matrix.values())) == 12
    assert all(
        set(row) == {"goal_approach", "goal_open", "goal_enter", "full_episode_command"}
        for row in matrix.values()
    )
    assert task["allow_resume_instruction_extension"] is True
    assert task["run_dir_name"].startswith("20261022_214058_")
    assert "allow_resume_semantic_adoption" not in task


def test_staff1_goal_plus_full_resume_targets_150k_in_original_run_on_wb6():
    plan = semantic_plan.load_plan(
        PRESETS_PATH, REPO_ROOT / "training_plan/staff1_goal_filtered_fork_jobs.json"
    )
    task = semantic_plan.resolve_task(plan, "staff1_goal_conditioned_filtered_full_mem")
    assert task["training_preset"] == "three_goal_plus_full"
    assert task["semantic_views_file"] == "semantic_views.json"
    assert task["allow_resume_instruction_extension"] is True
    assert task["run_dir_name"].startswith("20261021_205355_")
    assert task["train_steps"] == 150_000
    matrix = semantic_plan.selected_matrix(plan, "staff1_goal_conditioned_filtered_full_mem")
    assert len(matrix) == 3 and sum(map(len, matrix.values())) == 12
    assert all("full_episode_command" in row for row in matrix.values())
    assert task["resources"] == {
        "node": "wb6",
        "gpu_ids": [0, 1, 2, 3],
        "main_process_port": 29500,
    }


def test_staff1_joint_resume_keeps_run_identity_and_targets_200k_on_wb2():
    plan = semantic_plan.load_plan(PRESETS_PATH, REPO_ROOT / "training_plan/staff1_joint_resume_jobs.json")
    task_id = "staff1_joint_full_mem"
    task = semantic_plan.resolve_task(plan, task_id)
    assert task["dataset_family"] == "staff1"
    assert task["memory_mode"] == "full_mem"
    assert task["training_preset"] == "three_stage_joint"
    assert task["train_steps"] == 200_000
    assert task["run_dir_name"] == (
        "20261008_105154_mem_pi05_b2_z1_vla_training_job_staff1_joint_full_mem_arm_mode_complete"
    )
    assert task["resources"] == {
        "node": "wb2",
        "gpu_ids": [0, 1, 2, 3],
        "main_process_port": 29500,
    }
    matrix = semantic_plan.selected_matrix(plan, task_id)
    assert len(matrix) == 3 and all(len(row) == 1 for row in matrix.values())


def test_stage1_contract_rejects_wrong_language(tmp_path):
    matrix = semantic_plan.load_plan(PRESETS_PATH, JOBS_PATH)
    with pytest.raises(ValueError, match="no sidecar coverage"):
        semantic_plan.validate_sidecar(
            matrix,
            "all_scenes_stage1_full_mem",
            _sidecar(tmp_path, intent="goal_open"),
        )


def test_three_goal_matrix_is_an_allowlist_not_a_per_episode_cartesian_requirement(tmp_path):
    plan = semantic_plan.load_plan(PRESETS_PATH, JOBS_PATH)
    sidecar = _sidecar(tmp_path)
    sample = json.loads(sidecar.read_text())
    sample["episodes"] = {}
    sample["intents"] = {
        goal: {"canonical_intent": goal, "instructions": [goal]}
        for goal in ("goal_approach", "goal_open", "goal_enter")
    }
    segments = [
        {"phase": phase, "frame_start": 10 * index, "frame_stop": 10 * (index + 1)}
        for index, phase in enumerate(("approach", "handle_press", "traversal"))
    ]
    views = []
    for goal, stop in (("goal_approach", 10), ("goal_open", 20), ("goal_enter", 30)):
        views.append(
            {
                "intent_id": goal,
                "frame_start": 0,
                "frame_stop": stop,
                "completion_frame": stop - 2,
                "status": "active",
                "action_supervision": "demonstrated",
            }
        )
        if stop < 30:
            views.append(
                {
                    "intent_id": goal,
                    "frame_start": stop,
                    "frame_stop": 30,
                    "status": "complete",
                    "action_supervision": "hold",
                }
            )
    sample["episodes"]["0"] = {"data_domain": "real", "segments": segments, "views": views}
    sample["episodes"]["1"] = {
        "data_domain": "real",
        "segments": [{"phase": "handle_press", "frame_start": 0, "frame_stop": 10}],
        "views": [
            {
                "intent_id": "goal_open",
                "frame_start": 0,
                "frame_stop": 10,
                "completion_frame": 8,
                "status": "active",
                "action_supervision": "demonstrated",
            }
        ],
    }
    sidecar.write_text(json.dumps(sample))
    assert semantic_plan.validate_sidecar(plan, "staff1_goal_conditioned_full_mem", sidecar)["episodes"] == 2
    sample["episodes"]["1"]["views"].append(dict(sample["episodes"]["1"]["views"][0]))
    sidecar.write_text(json.dumps(sample))
    with pytest.raises(ValueError, match="duplicate"):
        semantic_plan.validate_sidecar(plan, "staff1_goal_conditioned_full_mem", sidecar)


def test_legacy_whole_episode_goal_sidecar_is_rejected_before_training(tmp_path):
    plan = semantic_plan.load_plan(PRESETS_PATH, JOBS_PATH)
    path = _sidecar(tmp_path)
    sample = json.loads(path.read_text())
    sample["provenance"] = {"builder": "build_goal_conditioned_semantic_views.py", "retained_episodes": 1068}
    path.write_text(json.dumps(sample))
    with pytest.raises(ValueError, match="Legacy goal sidecar"):
        semantic_plan.validate_sidecar(plan, "all_scenes_stage1_full_mem", path)


def test_inline_task_contract_is_equivalent_to_preset(tmp_path):
    payload = semantic_plan.load_plan(PRESETS_PATH, JOBS_PATH)
    payload["tasks"]["inline_stage1"] = {
        "dataset_family": "staff1",
        "resources": {
            "node": "f",
            "gpu_ids": [0, 1, 2, 3],
            "main_process_port": 29500,
        },
        "state_weights": {"approach": 1.0},
        "state_instruction_matrix": {
            "approach": {
                "goal_approach": {
                    "status": "active",
                    "action_supervision": "demonstrated",
                    "completion_boundary": "goal_end",
                }
            }
        },
    }
    inline_path = tmp_path / "jobs.json"
    inline_path.write_text(
        json.dumps({"format": "lerobot.training_jobs", "version": 1, "jobs": payload["tasks"]}),
        encoding="utf-8",
    )
    loaded = semantic_plan.load_plan(PRESETS_PATH, inline_path)
    assert semantic_plan.state_weights(loaded, "inline_stage1") == semantic_plan.state_weights(
        loaded, "all_scenes_stage1_full_mem"
    )
    assert semantic_plan.selected_matrix(loaded, "inline_stage1") == semantic_plan.selected_matrix(
        loaded, "all_scenes_stage1_full_mem"
    )


def test_goal_conditioned_contract_covers_every_state_and_goal():
    payload = semantic_plan.load_plan(PRESETS_PATH, JOBS_PATH)
    task = payload["tasks"]["staff1_goal_conditioned_full_mem"]
    matrix = semantic_plan.selected_matrix(payload, "staff1_goal_conditioned_full_mem")
    assert task["data_recipe"] == "staff1"
    assert "semantic_views_file" not in task
    assert set(matrix) == {"approach", "handle_press", "traversal"}
    assert all(
        set(relations) == {"goal_approach", "goal_open", "goal_enter"} for relations in matrix.values()
    )
    assert matrix["approach"]["goal_open"]["completion_boundary"] == "future_goal_end"
    assert matrix["handle_press"]["goal_approach"] == {
        "status": "complete",
        "action_supervision": "hold",
        "completion_boundary": "none",
    }


def test_task_cannot_mix_preset_and_inline_matrix(tmp_path):
    payload = semantic_plan.load_plan(PRESETS_PATH, JOBS_PATH)
    payload["tasks"]["invalid"] = {
        "dataset_family": "staff1",
        "resources": {
            "node": "f",
            "gpu_ids": [0, 1, 2, 3],
            "main_process_port": 29500,
        },
        "training_preset": "stage1_only",
        "state_weights": {"approach": 1.0},
        "state_instruction_matrix": payload["training_presets"]["stage1_only"]["state_instruction_matrix"],
    }
    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text(
        json.dumps({"format": "lerobot.training_jobs", "version": 1, "jobs": payload["tasks"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly one semantic configuration form"):
        semantic_plan.load_plan(PRESETS_PATH, invalid_path)


def test_full_episode_preset_extends_three_goals_without_changing_existing_relations():
    plan = semantic_plan.load_plan(PRESETS_PATH, JOBS_PATH)
    presets = plan["training_presets"]
    old = presets["three_goal_conditioned"]
    new = presets["three_goal_plus_full"]
    assert new["state_weights"] == old["state_weights"]
    for state, relations in new["state_instruction_matrix"].items():
        assert {key: value for key, value in relations.items() if key != "full_episode_command"} == (
            old["state_instruction_matrix"][state]
        )
        assert relations["full_episode_command"] == {
            "status": "active",
            "action_supervision": "demonstrated",
            "completion_boundary": "goal_end" if state == "traversal" else "future_goal_end",
        }


def test_two_gpu_task_is_valid():
    plan = semantic_plan.load_plan(PRESETS_PATH, JOBS_PATH)
    task = semantic_plan.resolve_task(plan, "staff1_stage3_full_mem")
    assert task["resources"] == {
        "node": "wb3",
        "gpu_ids": [0, 1],
        "main_process_port": 29500,
    }
    assert task["train_steps"] == 70_000


def test_object_grasp_uses_shared_full_mem_without_implicit_historical_resume():
    plan = semantic_plan.load_plan(PRESETS_PATH, OBJECT_GRASP_JOBS_PATH)
    task = semantic_plan.resolve_task(plan, "staff3_object_grasp_full_mem")
    assert task["dataset_family"] == "staff3_grasp"
    assert task["memory_mode"] == "full_mem"
    assert task["train_steps"] == 50_000
    assert "allow_resume_semantic_adoption" not in task
    assert "allow_resume_artifact_adoption" not in task
    assert "run_dir_name" not in task
    assert task["training_preset"] == "grasp"
    assert semantic_plan.selected_matrix(plan, "staff3_object_grasp_full_mem") == {
        "object_grasp": {
            "object_grasp": {
                "status": "active",
                "action_supervision": "demonstrated",
                "completion_boundary": "goal_end",
            }
        }
    }


@pytest.mark.parametrize(
    "jobs_file",
    ["object_grasp_training_jobs.json", "object_grasp_camera_fixed_jobs.json"],
)
def test_grasp_tasks_share_the_named_preset_and_validate_grasp_views(tmp_path, jobs_file):
    plan = semantic_plan.load_plan(PRESETS_PATH, REPO_ROOT / "training_plan" / jobs_file)
    task_id, task = next(iter(plan["tasks"].items()))
    task = semantic_plan.resolve_task(plan, task_id)
    assert task["training_preset"] == "grasp"
    assert "state_weights" not in task and "state_instruction_matrix" not in task
    assert task["dataset_family"] == "staff3_grasp"
    assert task["memory_mode"] == "full_mem"
    assert task["train_steps"] == 50_000
    assert task["resources"] == {
        "node": "wb5",
        "gpu_ids": [0, 1, 2, 3],
        "main_process_port": 29500,
    }
    assert semantic_plan.state_weights(plan, task_id) == {"object_grasp": 1.0}
    sidecar = _sidecar(tmp_path, intent="object_grasp")
    sample = json.loads(sidecar.read_text())
    sample["episodes"]["0"]["segments"][0]["phase"] = "object_grasp"
    sidecar.write_text(json.dumps(sample))
    assert semantic_plan.validate_sidecar(plan, task_id, sidecar) == {
        "episodes": 1,
        "segments": 1,
        "frames": 10,
    }


@pytest.mark.parametrize(
    "preset,reference,selected_segments",
    [
        ("pull_stage1", "stage1_only", 1),
        ("pull_stage2", "stage2_only", 1),
        ("pull_stage3", "stage3_only", 1),
        ("pull_joint", "three_stage_joint", 3),
    ],
)
def test_pull_presets_use_separate_recordings_with_matching_phase_language(
    tmp_path, preset, reference, selected_segments
):
    jobs = tmp_path / "pull_jobs.json"
    jobs.write_text(
        json.dumps(
            {
                "format": "lerobot.training_jobs",
                "version": 1,
                "jobs": {
                    "pull_test": {
                        "dataset_family": "pull_door",
                        "training_preset": preset,
                        "resources": {"node": "f", "gpu_ids": [0, 1, 2, 3], "main_process_port": 29500},
                    }
                },
            }
        )
    )
    plan = semantic_plan.load_plan(PRESETS_PATH, jobs)
    assert semantic_plan.resolve_task(plan, "pull_test")["dataset_family"] == "pull_door"
    assert plan["training_presets"][preset] == plan["training_presets"][reference]
    intents, episodes = {}, {}
    for index, (phase, goal, instruction) in enumerate(
        [
            ("approach", "goal_approach", "Approach the door."),
            ("handle_press", "goal_open", "Pull the door open toward yourself."),
            ("traversal", "goal_enter", "Pull open the door and walk inside."),
        ]
    ):
        intents[goal] = {"canonical_intent": goal, "instructions": [instruction]}
        episodes[str(index)] = {
            "data_domain": "real",
            "source_path": f"/pull/independent_recording_{index}.bag",
            "segments": [{"phase": phase, "frame_start": 0, "frame_stop": 10}],
            "views": [
                {
                    "intent_id": goal,
                    "frame_start": 0,
                    "frame_stop": 10,
                    "completion_frame": 8,
                    "status": "active",
                    "action_supervision": "demonstrated",
                }
            ],
        }
    sidecar = tmp_path / "pull_views.json"
    sidecar.write_text(
        json.dumps(
            {
                "format": "lerobot.semantic_views",
                "version": 1,
                "intents": intents,
                "episodes": episodes,
            }
        )
    )
    assert semantic_plan.validate_sidecar(plan, "pull_test", sidecar) == {
        "episodes": 3,
        "segments": selected_segments,
        "frames": 10 * selected_segments,
    }
    if preset == "pull_joint":
        # A missing post-handle recording cannot silently become joint coverage.
        payload = json.loads(sidecar.read_text())
        del payload["episodes"]["2"]
        sidecar.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match="no sidecar coverage"):
            semantic_plan.validate_sidecar(plan, "pull_test", sidecar)


def test_all_scenes_simulation_fork_contracts_are_explicit():
    plan = semantic_plan.load_plan(PRESETS_PATH, ALL_SCENES_SIMULATION_JOBS_PATH)
    expected = {
        "all_scenes_simulation_stage1_full_mem_100k_to_150k": ("stage1_only", "f"),
        "all_scenes_simulation_stage2_full_mem_100k_to_150k": ("stage2_only", "wb1"),
        "all_scenes_simulation_stage3_full_mem_100k_to_150k": ("stage3_only", "wb2"),
    }
    assert set(plan["tasks"]) == set(expected)
    for task_id, (preset, node) in expected.items():
        task = semantic_plan.resolve_task(plan, task_id)
        assert task["dataset_family"] == "all_scenes_simulation"
        assert task["memory_mode"] == "full_mem"
        assert task["training_preset"] == preset
        assert task["train_steps"] == 150_000
        assert task["resources"] == {
            "node": node,
            "gpu_ids": [0, 1, 2, 3],
            "main_process_port": 29500,
        }

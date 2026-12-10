"""An explicit corrected-label fork preserves all unrelated resume contracts."""
import copy
import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from lerobot.configs.train import is_ee_reference_fallback_metadata_update
from lerobot.policies.pi05.transformed_action_stats import transformed_action_schemas_equal


def pair():
    old = {"action": {"z1_representation": "ee_state_delta", "ee_supervision_source": "recorded_action"},
           "memory": {"enabled": True}}
    new = copy.deepcopy(old)
    new["action"].update(ee_reference_fallback="supervision_mount_v1",
                         ee_live_position_frame="physical_live_v1",
                         ee_training_fallback="measured_state_in_supervision_installation")
    return old, new


def test_metadata_upgrade_only_allows_reference_change():
    old, new = pair()
    assert is_ee_reference_fallback_metadata_update(old, new)
    assert not is_ee_reference_fallback_metadata_update(new, old)
    assert not is_ee_reference_fallback_metadata_update(old, old)
    for key, value in [("ee_supervision_source", "control_action"),
                       ("ee_live_position_frame", "wrong"), ("z1_representation", "ee_delta")]:
        invalid = copy.deepcopy(new)
        invalid["action"][key] = value
        assert not is_ee_reference_fallback_metadata_update(old, invalid)
    invalid = copy.deepcopy(new)
    invalid["memory"]["enabled"] = False
    assert not is_ee_reference_fallback_metadata_update(old, invalid)


def test_statistics_migration_requires_explicit_gate_and_no_other_changes():
    old, new = pair()
    saved = {"schema": old["action"]}
    measured = {"schema": {**old["action"], "ee_reference_fallback": "supervision_mount_v1"}}
    assert not transformed_action_schemas_equal(saved, measured)
    assert transformed_action_schemas_equal(saved, measured, allow_ee_reference_fallback_update=True)
    assert not transformed_action_schemas_equal(measured, saved, allow_ee_reference_fallback_update=True)
    invalid = copy.deepcopy(measured)
    invalid["schema"]["action_names"] = ["changed"]
    assert not transformed_action_schemas_equal(saved, invalid, allow_ee_reference_fallback_update=True)
    invalid["schema"]["ee_supervision_source"] = "control_action"
    assert not transformed_action_schemas_equal(saved, invalid, allow_ee_reference_fallback_update=True,
                                               allow_ee_source_update=True)


@pytest.mark.parametrize("fork,data,objective,accepted", [
    (False, False, False, False), (False, True, True, False),
    (True, False, True, False), (True, True, False, False), (True, True, True, True),
])
def test_entrypoint_explicit_upgrade_requires_audited_fork(tmp_path, fork, data, objective, accepted):
    root = Path(__file__).resolve().parents[2]
    model = tmp_path / "old/checkpoints/000500/pretrained_model"
    model.mkdir(parents=True)
    (model / "train_config.json").write_text(json.dumps({"policy": {}}))
    args = ["bash", str(root / "train_vla_pi05.sh"), "--dry-run=true",
            f"--output-root={tmp_path}/out", f"--resume-checkpoint={model.parent}",
            "--ee-reference-fallback=supervision_mount_v1",
            f"--resume-with-updated-dataset={str(data).lower()}",
            f"--resume-with-updated-training-objective={str(objective).lower()}"]
    if fork:
        args.append("--resume-new-run-name=corrected")
    env = {k: v for k, v in os.environ.items() if k != "LEROBOT_RUNTIME_BIN"}
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=10)
    assert (result.returncode == 0) == accepted, result.stderr
    if accepted:
        flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
        assert flags["--policy.ee_reference_fallback"] == "supervision_mount_v1"
        assert flags["--resume"] == "true"
        assert flags["--wandb.resume_training_run"] == "false"

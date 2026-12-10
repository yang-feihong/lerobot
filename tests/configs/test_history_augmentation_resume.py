import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config


@pytest.mark.parametrize(
    "explicit,unrelated,accepted",
    [
        (False, False, False),
        (True, False, True),
        (True, True, False),
    ],
)
def test_resume_only_allows_explicit_training_clock_change(
    tmp_path, monkeypatch, explicit, unrelated, accepted
):
    root = tmp_path / "045000/pretrained_model"
    root.mkdir(parents=True)
    config_path = root / "train_config.json"
    dataset = DatasetConfig(repo_id="test")
    config_path.write_text(
        json.dumps(
            {
                "dataset": {
                    "semantic_domain_weights": dataset.semantic_domain_weights,
                    "semantic_instruction_domain_weights": dataset.semantic_instruction_domain_weights,
                }
            }
        )
    )
    policy = PI05Config(device="cpu", state_action_encoding="continuous", action_history_enabled=False,
                        ee_reference_input_mode="ee_reference_only_v1",
                        ee_delta_reference="previous_command", z1_action_representation="ee_state_delta",
                        control_frequency_hz=50.)
    policy.io_schema_resolved = True
    policy._save_pretrained(root)
    (root / "pi05_transformed_action_stats.json").write_text(json.dumps(
        {"schema": {"ee_reference_input_mode": "ee_reference_only_v1"}}))
    (root / "policy_preprocessor.json").write_text(json.dumps({"steps": [{
        "registry_name": "pi05_split_action_history_processor", "config": {
            "ee_reference_input_mode": "ee_reference_only_v1", "history_length": 1}}]}))
    saved = policy.deployment_metadata()
    metadata = root / "pi05_deployment_metadata.json"
    metadata.write_text(json.dumps(saved))
    policy.state_history_augmentation = True
    if unrelated:
        policy.chunk_size += 1

    def cli(key):
        if key == "config_path":
            return str(config_path)
        if key == "policy.state_history_augmentation" and explicit:
            return "true"
        return None

    monkeypatch.setattr("lerobot.configs.train.parser.parse_arg", cli)
    cfg = TrainPipelineConfig(dataset=dataset, policy=policy, resume=True)
    if accepted:
        cfg._resolve_resume_checkpoint()
        assert cfg.checkpoint_path == root.parent
        assert cfg.policy.state_history_augmentation
    else:
        with pytest.raises(ValueError, match="metadata disagrees"):
            cfg._resolve_resume_checkpoint()
    assert json.loads(metadata.read_text()) == saved


@pytest.mark.parametrize("override", [None, "true", "false"])
def test_shell_resume_forwards_only_explicit_clock_override(tmp_path, override):
    repo = Path(__file__).resolve().parents[2]
    model = tmp_path / "old/checkpoints/045000/pretrained_model"
    model.mkdir(parents=True)
    (model / "train_config.json").write_text(json.dumps({"policy": {}}))
    args = [
        "bash",
        str(repo / "train_vla_pi05.sh"),
        "--dry-run=true",
        f"--output-root={tmp_path}/out",
        f"--resume-checkpoint={model.parent}",
    ]
    if override is not None:
        args.append(f"--state-history-augmentation={override}")
    env = {key: value for key, value in os.environ.items() if key != "LEROBOT_RUNTIME_BIN"}
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=15, check=True)
    flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
    assert flags.get("--policy.state_history_augmentation") == override
    assert flags["--resume"] == "true"


def test_auto_recovery_preserves_explicit_clock_override():
    script = (Path(__file__).resolve().parents[2] / "train_vla_pi05.sh").read_text()
    assert 'recovery_args+=(--resume-arg="--state-history-augmentation=$state_history_augmentation")' in script

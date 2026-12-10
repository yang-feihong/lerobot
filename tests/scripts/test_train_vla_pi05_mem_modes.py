"""Validate launch arguments without starting training or requiring a GPU."""

import os
import shlex
import subprocess
import tempfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "train_vla_pi05.sh"


def dry_run(*args):
    env = os.environ.copy()
    env.pop("LEROBOT_RUNTIME_BIN", None)
    with tempfile.TemporaryDirectory() as output_root:
        return subprocess.run(
            ["bash", str(SCRIPT), "--dry-run=true", "--model-ee-frame=legacy", f"--output-root={output_root}", *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=10,
        )


def test_mem_is_enabled_by_default():
    result = dry_run()
    assert result.returncode == 0, result.stderr
    flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
    assert "--policy.mem_vit_checkpoint" in flags


def test_initialization_statistics_are_explicit_without_model_resume():
    result = dry_run('--initialization-stats-path=/run/pi05_transformed_action_stats.json')
    assert result.returncode == 0, result.stderr
    flags = dict(arg.split('=', 1) for arg in shlex.split(result.stdout) if arg.startswith('--'))
    assert flags['--initialization_stats_path'] == '/run/pi05_transformed_action_stats.json'
    assert flags.get('--resume', 'false') == 'false'


@pytest.mark.parametrize("source", ["control_action", "recorded_action"])
def test_ee_source_is_forwarded_without_requiring_a_custom_profile(source):
    result = dry_run(f"--ee-supervision-source={source}", "--action-history-enabled=true", "--ee-reference-input-mode=legacy_history")
    assert result.returncode == 0, result.stderr
    flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
    assert flags["--policy.ee_supervision_source"] == source
    assert flags["--policy.action_history_enabled"] == "true"


def test_unknown_ee_source_is_rejected():
    result = dry_run("--ee-supervision-source=typo")
    assert result.returncode != 0
    assert "EE supervision source" in result.stderr


@pytest.mark.parametrize('fork,update_data,update_objective,accepted', [
    (False, False, False, False), (False, True, True, False),
    (True, False, True, False), (True, True, False, False), (True, True, True, True),
])
def test_ee_source_change_requires_explicit_fork(tmp_path, fork, update_data, update_objective, accepted):
    import json
    checkpoint = tmp_path / 'run/checkpoints/000500'
    pretrained = checkpoint / 'pretrained_model'
    pretrained.mkdir(parents=True)
    (pretrained / 'train_config.json').write_text(json.dumps({'policy': {'ee_supervision_source': 'control_action'}}))
    args = [f'--resume-checkpoint={checkpoint}', '--ee-supervision-source=recorded_action',
            f'--resume-with-updated-dataset={str(update_data).lower()}',
            f'--resume-with-updated-training-objective={str(update_objective).lower()}']
    if fork:
        args += ['--resume-new-run-name=raw_fork']
    result = dry_run(*args)
    assert (result.returncode == 0) == accepted, result.stderr
    if accepted:
        flags = dict(arg.split('=', 1) for arg in shlex.split(result.stdout) if arg.startswith('--'))
        assert flags['--policy.ee_supervision_source'] == 'recorded_action'
        assert flags['--resume'] == 'true'


def test_previous_command_reference_requires_history_and_is_forwarded():
    result = dry_run("--ee-delta-reference=previous_command", "--z1-action-representation=ee_state_delta",
                     "--action-history-enabled=true", "--ee-reference-input-mode=legacy_history")
    assert result.returncode == 0, result.stderr
    flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
    assert flags["--policy.ee_delta_reference"] == "previous_command"
    result = dry_run("--ee-delta-reference=previous_command", "--z1-action-representation=ee_state_delta",
                     "--action-history-enabled=false", "--ee-reference-input-mode=legacy_history")
    assert result.returncode != 0
    assert "requires action history" in result.stderr


def test_new_training_defaults_to_physical_tool_frame(tmp_path):
    output = tmp_path / "not-created-by-dry-run"
    result = subprocess.run(
        ["bash", str(SCRIPT), "--dry-run=true", f"--output-root={output}"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert not output.exists()
    flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
    assert flags["--policy.model_ee_frame"] == "physical"
    assert flags["--policy.ee_reference_fallback"] == "supervision_mount_v1"


def test_reference_fallback_is_fresh_only_and_resume_inherits(tmp_path):
    result = dry_run("--ee-reference-fallback=physical_state_v0")
    assert result.returncode == 0, result.stderr
    flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
    assert flags["--policy.ee_reference_fallback"] == "physical_state_v0"
    assert dry_run("--ee-reference-fallback=typo").returncode != 0
    import json
    pretrained = tmp_path / "run/checkpoints/000500/pretrained_model"
    pretrained.mkdir(parents=True)
    (pretrained / "train_config.json").write_text(json.dumps({"policy": {"ee_supervision_source": "recorded_action"}}))
    result = dry_run(f"--resume-checkpoint={pretrained.parent}")
    assert result.returncode == 0, result.stderr
    flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
    assert "--policy.ee_reference_fallback" not in flags


@pytest.mark.parametrize("frame", ["legacy", "physical"])
def test_tool_frame_choice_is_forwarded_to_policy(frame):
    result = dry_run(f"--model-ee-frame={frame}")
    assert result.returncode == 0, result.stderr
    flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
    assert flags["--policy.model_ee_frame"] == frame


@pytest.mark.parametrize("finetune", ["lora", "expert", "full"])
@pytest.mark.parametrize("vision", [None, "full", "lora", "frozen"])
@pytest.mark.parametrize("freeze", [False, True])
def test_mem_launch_mode_contract(tmp_path, finetune, vision, freeze):
    checkpoint = tmp_path / "mem.pt"
    checkpoint.touch()
    args = [
        "--enable-mem=true",
        f"--mem-vit-checkpoint={checkpoint}",
        f"--finetune-mode={finetune}",
        f"--freeze-vision-encoder={str(freeze).lower()}",
        "--video-backend=pyav",
    ]
    if vision is not None:
        args.append(f"--mem-vit-finetune-mode={vision}")
    result = dry_run(*args)
    if vision == "lora" and finetune != "lora" and not freeze:
        assert result.returncode == 2
        assert "MEM LoRA requires" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
    expected = (
        "frozen" if freeze or vision == "frozen" else vision or ("lora" if finetune == "lora" else "full")
    )
    assert flags["--policy.mem_vit_finetune_mode"] == expected
    assert flags["--policy.freeze_vision_encoder"] == str(expected == "frozen").lower()
    assert flags["--dataset.video_backend"] == "pyav"
    assert ("--peft.method_type" in flags) == (finetune == "lora")
    if finetune == "lora":
        assert flags["--policy.peft_train_active_modules_only"] == "true"


def test_resume_does_not_override_saved_vision_or_peft_strategy(tmp_path):
    checkpoint = tmp_path / "run/checkpoints/000500"
    pretrained = checkpoint / "pretrained_model"
    pretrained.mkdir(parents=True)
    (pretrained / "train_config.json").write_text("{}")
    result = dry_run(f"--resume-checkpoint={checkpoint}", "--enable-mem=true")
    assert result.returncode == 0, result.stderr
    flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
    assert flags["--resume"] == "true"
    assert flags["--config_path"] == str(pretrained / "train_config.json")
    assert "--policy.mem_vit_finetune_mode" not in flags
    assert "--policy.freeze_vision_encoder" not in flags
    assert "--policy.peft_train_active_modules_only" not in flags
    assert "--peft.method_type" not in flags


def test_resume_can_adopt_locked_portable_artifacts(tmp_path):
    checkpoint = tmp_path / "run/checkpoints/000500"
    pretrained = checkpoint / "pretrained_model"
    pretrained.mkdir(parents=True)
    (pretrained / "train_config.json").write_text("{}")
    result = dry_run(
        f"--resume-checkpoint={checkpoint}",
        "--policy-base-artifact-id=policy-v1",
        f"--policy-base-sha256={'1' * 64}",
        "--mem-vit-artifact-id=mem-v1",
        f"--mem-vit-sha256={'2' * 64}",
        "--policy-tokenizer-artifact-id=tokenizer-v1",
        f"--policy-tokenizer-sha256={'3' * 64}",
    )
    assert result.returncode == 0, result.stderr
    flags = dict(arg.split("=", 1) for arg in shlex.split(result.stdout) if arg.startswith("--"))
    assert flags["--policy.policy_base_artifact_id"] == "policy-v1"
    assert flags["--policy.mem_vit_artifact_id"] == "mem-v1"
    assert flags["--policy.policy_tokenizer_artifact_id"] == "tokenizer-v1"
    assert flags["--policy.mem_vit_base_weights_embedded"] == "false"
    assert flags["--policy.mem_vit_embedded_tensor_count"] == "0"


@pytest.mark.parametrize(
    "arg",
    [
        "--mem-vit-finetune-mode=invalid",
        "--freeze-vision-encoder=yes",
        "--lora-rank=0",
        "--lora-alpha=-1",
        "--video-backend=invalid",
    ],
)
def test_invalid_new_launch_options_fail_early(arg):
    assert dry_run(arg).returncode == 2

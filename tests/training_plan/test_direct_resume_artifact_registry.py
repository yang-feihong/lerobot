"""The direct resume entry point must not require launcher-only environment."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def resume_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copy2(ROOT / "train_vla_pi05.sh", repo)
    (repo / "src").symlink_to(ROOT / "src", target_is_directory=True)
    (repo / "training_plan").mkdir()
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"fixture")
    registry = repo / "training_plan/base_artifact_registry.json"
    registry.write_text(
        json.dumps(
            {
                "format": "lerobot.base_artifact_registry",
                "version": 1,
                "artifacts": {"fixture_base": {"path": str(base)}},
            }
        )
    )
    checkpoint = tmp_path / "run/checkpoints/009500"
    model = checkpoint / "pretrained_model"
    model.mkdir(parents=True)
    (model / "train_config.json").write_text('{"policy":{},"steps":100000}')
    (model / "base_artifacts.json").write_text(
        json.dumps(
            {
                "format": "lerobot.base_artifacts",
                "version": 1,
                "requirements": {
                    "policy_base": {
                        "artifact_id": "fixture_base",
                        "kind": "directory",
                        "fingerprint_file": "model.safetensors",
                        "sha256": hashlib.sha256(b"fixture").hexdigest(),
                    }
                },
            }
        )
    )
    return repo, checkpoint, registry, base


def run_resume(resume_repo, registry_override=None):
    repo, checkpoint, _, _ = resume_repo
    env = {**os.environ, "LEROBOT_RUNTIME_BIN": "", "VLA_STORAGE_ROOT": str(repo / "data")}
    env.pop("LEROBOT_ARTIFACT_REGISTRY", None)
    if registry_override is not None:
        env["LEROBOT_ARTIFACT_REGISTRY"] = str(registry_override)
    return subprocess.run(
        [
            "bash",
            str(repo / "train_vla_pi05.sh"),
            "--dry-run=true",
            f"--resume-checkpoint={checkpoint}",
            "--gpu-id=0,1,2,3",
        ],
        env=env,
        capture_output=True,
        text=True,
    )


def test_direct_resume_resolves_default_registry_without_environment(resume_repo):
    config = resume_repo[1] / "pretrained_model/train_config.json"
    original = config.read_bytes()
    result = run_resume(resume_repo)
    assert result.returncode == 0, result.stderr
    assert "--resume=true" in result.stdout
    assert "--resume_with_updated_dataset=false" in result.stdout
    assert config.read_bytes() == original


def test_explicit_registry_takes_precedence(resume_repo):
    _, _, registry, _ = resume_repo
    custom = registry.with_name("custom.json")
    shutil.copy2(registry, custom)
    registry.unlink()
    result = run_resume(resume_repo, custom)
    assert result.returncode == 0, result.stderr


def test_bad_explicit_registry_does_not_fall_back(resume_repo):
    result = run_resume(resume_repo, resume_repo[0] / "missing.json")
    assert result.returncode != 0
    assert "missing.json" in result.stderr


def test_missing_base_fails_in_preflight(resume_repo):
    (resume_repo[3] / "model.safetensors").unlink()
    result = run_resume(resume_repo)
    assert result.returncode != 0
    assert "Artifact fingerprint file does not exist" in result.stderr
    assert "lerobot_train" not in result.stdout


def test_unregistered_base_fails_in_preflight(resume_repo):
    registry = resume_repo[2]
    content = json.loads(registry.read_text())
    content["artifacts"] = {}
    registry.write_text(json.dumps(content))
    result = run_resume(resume_repo)
    assert result.returncode != 0
    assert "required by the checkpoint but absent" in result.stderr


def test_changed_base_fails_in_preflight(resume_repo):
    (resume_repo[3] / "model.safetensors").write_bytes(b"changed")
    result = run_resume(resume_repo)
    assert result.returncode != 0
    assert "SHA256 mismatch" in result.stderr


def test_legacy_checkpoint_does_not_require_registry(resume_repo):
    (resume_repo[1] / "pretrained_model/base_artifacts.json").unlink()
    result = run_resume(resume_repo, resume_repo[0] / "missing.json")
    assert result.returncode == 0, result.stderr

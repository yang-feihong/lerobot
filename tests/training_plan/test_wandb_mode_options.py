import os
from pathlib import Path
import shlex
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ["online", "offline", "disabled"])
def test_explicit_wandb_mode(tmp_path, mode):
    result = subprocess.run(
        ["bash", str(ROOT / "train_vla_pi05.sh"), "--dry-run=true", f"--wandb-mode={mode}"],
        env={**os.environ, "VLA_STORAGE_ROOT": str(tmp_path), "LEROBOT_RUNTIME_BIN": ""},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert f"--wandb.mode={mode}" in shlex.split(result.stdout)


def test_plan_passes_explicit_mode():
    assert '--wandb-mode="${WANDB_MODE:-online}"' in (ROOT / "training_plan/launch.sh").read_text()


def test_invalid_mode_is_rejected(tmp_path):
    result = subprocess.run(
        ["bash", str(ROOT / "train_vla_pi05.sh"), "--dry-run=true", "--wandb-mode=invalid"],
        env={**os.environ, "VLA_STORAGE_ROOT": str(tmp_path), "LEROBOT_RUNTIME_BIN": ""},
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "Invalid --wandb-mode" in result.stderr

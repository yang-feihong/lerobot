"""Exercise the exact stdlib-only save retry helper without importing the GPU stack."""

import ast
import logging
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "src/lerobot/scripts/lerobot_train.py"


def save_helper():
    tree = ast.parse(SOURCE.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_run_checkpoint_save_with_retry"
    )
    namespace = {
        "Path": Path,
        "Callable": Callable,
        "time": time,
        "logging": logging,
        "shutil": shutil,
        "CHECKPOINT_SAVE_RETRY_INTERVAL_S": 600,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[function.name]


@pytest.mark.parametrize(
    "error",
    [
        "CUDA error: an illegal instruction was encountered",
        "CUDA error: an illegal memory access was encountered",
        "CUDA error: device-side assert triggered",
    ],
)
def test_cuda_context_failure_escapes_save_retry(tmp_path, error):
    sleeps = []

    def failed_save():
        raise RuntimeError(error)

    with pytest.raises(RuntimeError, match="CUDA error"):
        save_helper()(tmp_path / "incomplete", failed_save, sleep_fn=sleeps.append)
    assert sleeps == []


def test_filesystem_failure_still_retries(tmp_path):
    attempts = []
    sleeps = []

    def save():
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("temporary storage outage")

    save_helper()(tmp_path / "checkpoint", save, sleep_fn=sleeps.append)
    assert len(attempts) == 2
    assert sleeps == [600]

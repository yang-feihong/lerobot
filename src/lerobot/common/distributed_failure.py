"""Fail a launcher-owned worker without hanging in distributed destructors."""

import json
import os
import sys
import traceback
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def run_training_cli(entrypoint: Callable[[], T]) -> T:
    """Preserve normal shutdown; fail an exceptional multi-rank CLI promptly.

    A failed rank must not enter Python/CUDA/NCCL finalizers while peers remain
    in collectives. torchrun owns the group lifecycle. Committed checkpoints
    and SQLite telemetry remain intact; no success or checkpoint is written.
    """
    try:
        return entrypoint()
    except Exception as error:
        try:
            from lerobot.common.training_flight_recorder import record_training_failure
            record_training_failure(error)
        except Exception:
            pass  # Preserve the original failure if diagnostic storage is unavailable.
        try:
            distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1 and "LOCAL_RANK" in os.environ
        except ValueError:
            distributed = False
        if not distributed:
            raise
        try:
            traceback.print_exc()
            print(
                "TRAIN_WORKER_FATAL "
                + json.dumps({"rank": os.environ.get("RANK"), "exception": type(error).__name__}),
                file=sys.stderr,
                flush=True,
            )
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(1)  # A broken log pipe must not enter CUDA/NCCL finalizers.

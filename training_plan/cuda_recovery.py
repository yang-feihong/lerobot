"""Progress-aware whole-worker-group CUDA recovery, outside CUDA-owning processes."""

import argparse
import fcntl
import json
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

FATAL_CUDA = re.compile(
    r"CUDA error:\s*(an illegal instruction was encountered|"
    r"an illegal memory access was encountered|unspecified launch failure|device-side assert triggered)",
    re.IGNORECASE,
)


def validate_tensor_file(path: Path) -> None:
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < header_size < 100_000_000:
            raise ValueError(f"Invalid safetensors header: {path}")
        header = json.loads(stream.read(header_size))
    offsets = [value["data_offsets"] for key, value in header.items() if key != "__metadata__"]
    if not offsets or any(start < 0 or end < start for start, end in offsets):
        raise ValueError(f"Invalid tensor offsets: {path}")
    if 8 + header_size + max(end for _, end in offsets) != path.stat().st_size:
        raise ValueError(f"Truncated safetensors payload: {path}")


def validate_checkpoint(checkpoint: Path, run_dir: Path, run_id: str | None) -> None:
    if checkpoint.parent != run_dir / "checkpoints" or not checkpoint.name.isdigit():
        raise ValueError("Checkpoint is outside this run")
    model = checkpoint / "pretrained_model"
    state = checkpoint / "training_state"
    config = json.loads((model / "train_config.json").read_text())
    step = json.loads((state / "training_step.json").read_text())["step"]
    if step != int(checkpoint.name) or not 0 < step <= config["steps"]:
        raise ValueError("Checkpoint step disagrees with training state")
    if config["wandb"]["run_id"] != run_id:
        raise ValueError("Checkpoint W&B run identity changed")
    for relative in [
        "config.json",
        "pi05_deployment_metadata.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    ]:
        json.loads((model / relative).read_text())
    for relative in ["optimizer_param_groups.json", "scheduler_state.json"]:
        json.loads((state / relative).read_text())
    for name in ["optimizer_state.safetensors", "rng_state.safetensors"]:
        validate_tensor_file(state / name)
    weights = [
        model / name
        for name in ["adapter_model.safetensors", "model.safetensors"]
        if (model / name).is_file()
    ]
    index = model / "model.safetensors.index.json"
    if index.is_file():
        weights.extend(model / name for name in set(json.loads(index.read_text())["weight_map"].values()))
    if not weights:
        raise ValueError("Checkpoint has no model weights")
    for path in weights:
        validate_tensor_file(path)
    if (model / "adapter_model.safetensors").is_file():
        json.loads((model / "adapter_config.json").read_text())
    # Validate processors/sidecars too; the resume entrypoint validates base artifact hashes.
    for path in model.rglob("*.json"):
        json.loads(path.read_text())
    for path in model.rglob("*.safetensors"):
        if path not in weights:
            validate_tensor_file(path)


def latest_checkpoint(run_dir: Path) -> Path:
    run_dir = run_dir.resolve()
    checkpoints = run_dir / "checkpoints"
    # The writer moves `last` only after weights, state, and all sidecars are saved.
    # Newer numbered directories can be interrupted writes and MUST NOT be selected.
    last_link = checkpoints / "last"
    if not last_link.is_symlink():
        raise ValueError("No committed checkpoint (checkpoints/last)")
    committed = last_link.resolve(strict=True)
    if committed.parent != checkpoints or not committed.name.isdigit():
        raise ValueError("Invalid last checkpoint pointer")
    config = json.loads((committed / "pretrained_model/train_config.json").read_text())
    run_id = config["wandb"]["run_id"]
    writer_logs = list((run_dir / "wandb/latest-run").glob("run-*.wandb"))
    if writer_logs:
        if len(writer_logs) != 1:
            raise ValueError("Ambiguous W&B writer identity")
        run_id = writer_logs[0].name.removeprefix("run-").removesuffix(".wandb")
    try:
        validate_checkpoint(committed, run_dir, run_id)
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        # A corrupt committed point is a storage/integrity fault. Rolling farther back
        # could leave newer numbered directories that confuse the writer's pruning.
        raise ValueError(f"No structurally complete committed recovery checkpoint: {error}") from error
    return committed


def failure_reason(log_file: Path | None) -> str | None:
    if log_file is None:
        return None
    with log_file.open("rb") as stream:
        stream.seek(max(0, log_file.stat().st_size - 2_000_000))
        match = FATAL_CUDA.search(stream.read().decode(errors="replace"))
    return match.group(1) if match else None


class Supervisor:
    def __init__(
        self,
        run_dir: Path,
        entrypoint: Path,
        resume_args: list[str],
        max_no_progress_restarts: int,
        delay: float,
        minimum_checkpoint_step: int = 0,
    ):
        self.run_dir = run_dir.resolve()
        self.entrypoint = entrypoint.resolve()
        self.resume_args = resume_args
        self.max_no_progress_restarts = max_no_progress_restarts
        self.delay = delay
        self.minimum_checkpoint_step = minimum_checkpoint_step
        self.stopped = threading.Event()
        self.stop_signal = signal.SIGTERM
        self.child = None
        self.worker_pid = None

    def stop(self, signum, _frame):
        self.stop_signal = signum
        self.stopped.set()
        target = self.child.pid if self.child is not None and self.child.poll() is None else self.worker_pid
        if target is not None:
            with suppress(ProcessLookupError):
                os.killpg(target, signal.SIGTERM)

    def event(self, **payload):
        # This stdlib-only supervisor is also used on Python 3.10 training hosts.
        record = {"time": datetime.now(timezone.utc).isoformat(), **payload}  # noqa: UP017
        print("CUDA recovery: " + json.dumps(record), flush=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "cuda_recovery_events.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")

    def run(
        self, initial_args: list[str], initial_pid: int | None = None, initial_log: Path | None = None
    ) -> int:
        # A fresh worker must create its own output directory. Reserving it here
        # races cfg.validate() and triggers the intentional overwrite guard.
        self.run_dir.parent.mkdir(parents=True, exist_ok=True)
        with (self.run_dir.parent / ("." + self.run_dir.name + ".cuda_recovery.lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            args = initial_args
            restarts = 0
            no_progress_restarts = 0
            # Compare durable recovery points, not transient log steps that may be replayed.
            last_link = self.run_dir / "checkpoints/last"
            progress_step = int(latest_checkpoint(self.run_dir).name) if last_link.exists() else 0
            while not self.stopped.is_set():
                log_file = initial_log
                self.worker_pid = initial_pid
                if initial_pid is not None:
                    # Bash exec preserves its actual child; waitpid does not poll/adopt strangers.
                    _, wait_status = os.waitpid(initial_pid, 0)
                    status = os.waitstatus_to_exitcode(wait_status)
                    initial_pid, initial_log = None, None
                else:
                    env = {
                        **os.environ,
                        "LEROBOT_CUDA_RECOVERY_CHILD": "1",
                        "LEROBOT_TRAIN_FOREGROUND": "true",
                    }
                    self.child = subprocess.Popen(
                        ["bash", str(self.entrypoint), *args],
                        env=env,
                        start_new_session=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    for line in self.child.stdout:
                        print(line, end="", flush=True)
                        if line.startswith("Log:"):
                            log_file = Path(line.split(":", 1)[1].strip())
                        if line.startswith("PID:"):
                            self.worker_pid = int(line.split(":", 1)[1].strip())
                    status = self.child.wait()
                if self.stopped.is_set() or status in [130, 143, -signal.SIGINT, -signal.SIGTERM]:
                    return 128 + self.stop_signal if self.stopped.is_set() else status
                if status == 0:
                    return 0
                reason = failure_reason(log_file)
                if reason is None or self.max_no_progress_restarts == 0:
                    self.event(
                        action="stop",
                        exit_code=status,
                        reason=reason,
                        restarts=restarts,
                        log=str(log_file),
                        no_progress_restart_limit=self.max_no_progress_restarts,
                    )
                    return status if status > 0 else 128 - status
                # The launch script gives accelerate its own session. Do not start a second
                # group while survivors of the failed group can still occupy GPUs/collectives.
                if self.worker_pid is not None:
                    try:
                        os.killpg(self.worker_pid, signal.SIGTERM)
                        for _ in range(50):
                            time.sleep(0.1)
                            try:
                                os.killpg(self.worker_pid, 0)
                            except ProcessLookupError:
                                break
                        else:
                            os.killpg(self.worker_pid, signal.SIGKILL)
                            raise ValueError("Old worker group did not exit cleanly; refusing another group")
                    except ProcessLookupError:
                        pass
                self.worker_pid = None
                checkpoint = latest_checkpoint(self.run_dir)
                if int(checkpoint.name) < self.minimum_checkpoint_step:
                    raise ValueError(
                        "No checkpoint has yet committed the explicitly updated training objective/data"
                    )
                step = int(checkpoint.name)
                if step < progress_step:
                    raise ValueError("Committed checkpoint regressed; refusing to discard durable progress")
                if step > progress_step:
                    no_progress_restarts = 0
                    progress_step = step
                if no_progress_restarts >= self.max_no_progress_restarts:
                    self.event(
                        action="stop",
                        exit_code=status,
                        reason=reason,
                        stop_reason="no_checkpoint_progress",
                        restarts=restarts,
                        no_progress_restarts=no_progress_restarts,
                        checkpoint=str(checkpoint),
                        log=str(log_file),
                    )
                    return status if status > 0 else 128 - status
                restarts += 1
                no_progress_restarts += 1
                self.event(
                    action="restart",
                    exit_code=status,
                    reason=reason,
                    restart=restarts,
                    no_progress_restarts=no_progress_restarts,
                    checkpoint=str(checkpoint),
                    failed_log=str(log_file),
                    delay_seconds=self.delay,
                )
                if self.stopped.wait(self.delay):
                    return 128 + self.stop_signal
                # Only execution settings survive; objective/data/optimizer/run ID come from ckpt.
                args = [f"--resume-checkpoint={checkpoint}", *self.resume_args]
        return 128 + self.stop_signal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--entrypoint", type=Path, required=True)
    parser.add_argument("--max-no-progress-restarts", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=60)
    parser.add_argument("--resume-arg", action="append", default=[])
    parser.add_argument("--initial-pid", type=int)
    parser.add_argument("--initial-log", type=Path)
    parser.add_argument("--minimum-checkpoint-step", type=int, default=0)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if (
        options.max_no_progress_restarts < 0
        or options.minimum_checkpoint_step < 0
        or not 0 <= options.retry_delay <= 86400
    ):
        parser.error("Restart count must be nonnegative and delay must be in [0,86400]")
    supervisor = Supervisor(
        options.run_dir,
        options.entrypoint,
        options.resume_arg,
        options.max_no_progress_restarts,
        options.retry_delay,
        options.minimum_checkpoint_step,
    )
    for signum in [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]:
        signal.signal(signum, supervisor.stop)
    args = options.args[1:] if options.args[:1] == ["--"] else options.args
    owns_initial_child = False
    try:
        if options.initial_pid is not None and (options.initial_pid <= 1 or options.initial_log is None):
            raise ValueError("An initial child PID requires its log file")
        if options.initial_pid is not None:
            os.waitid(os.P_PID, options.initial_pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            owns_initial_child = True
        return supervisor.run(args, options.initial_pid, options.initial_log)
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        # If adoption/locking failed, never strand the child launched before Bash exec.
        if owns_initial_child:
            try:
                os.killpg(options.initial_pid, signal.SIGTERM)
                for _ in range(50):
                    if os.waitpid(options.initial_pid, os.WNOHANG)[0]:
                        break
                    time.sleep(0.1)
                else:
                    os.killpg(options.initial_pid, signal.SIGKILL)
                os.waitpid(options.initial_pid, 0)
            except (ProcessLookupError, ChildProcessError):
                pass
        print(f"CUDA recovery refused: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())

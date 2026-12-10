import fcntl
import importlib.util
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[2] / "training_plan/cuda_recovery.py"
spec = importlib.util.spec_from_file_location("cuda_recovery", MODULE)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


def tensor(path):
    header = json.dumps({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))


def checkpoint(run, step, *, commit=True):
    path = run / "checkpoints" / f"{step:06d}"
    model, state = path / "pretrained_model", path / "training_state"
    model.mkdir(parents=True)
    state.mkdir()
    for name in [
        "config.json",
        "pi05_deployment_metadata.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
        "adapter_config.json",
    ]:
        (model / name).write_text("{}")
    (model / "train_config.json").write_text(json.dumps({"steps": 100000, "wandb": {"run_id": "same-id"}}))
    (state / "training_step.json").write_text(json.dumps({"step": step}))
    for name in ["optimizer_param_groups.json", "scheduler_state.json"]:
        (state / name).write_text("{}")
    tensor(model / "adapter_model.safetensors")
    tensor(state / "optimizer_state.safetensors")
    tensor(state / "rng_state.safetensors")
    if commit:
        last = run / "checkpoints/last"
        last.unlink(missing_ok=True)
        last.symlink_to(path.name)
    return path


@pytest.fixture
def run(tmp_path):
    path = tmp_path / "run"
    checkpoint(path, 500)
    return path


def fake_entry(run, *, fail_count=1, error="CUDA error: an illegal instruction was encountered", exit_code=1):
    entry = run / "train.sh"
    entry.write_text("#!/bin/bash\nexec " + sys.executable + " -u " + str(run / "worker.py") + ' "$@"\n')
    (run / "worker.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        f"root=Path({str(run)!r})\n"
        "countfile=root/'count'\nn=int(countfile.read_text())+1 if countfile.exists() else 1\n"
        "countfile.write_text(str(n))\n"
        "with (root/'args.jsonl').open('a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
        "log=root/f'attempt{n}.log'\n"
        f"log.write_text({error!r})\n"
        "print(f'Log: {log}', flush=True)\n"
        f"sys.exit({exit_code} if n<={fail_count} else 0)\n"
    )
    return entry


def command(run, entry, max_restarts=3):
    return [
        sys.executable,
        str(MODULE),
        "--run-dir",
        str(run),
        "--entrypoint",
        str(entry),
        "--max-no-progress-restarts",
        str(max_restarts),
        "--retry-delay",
        "0",
        "--resume-arg=--gpu-id=0,1,2,3",
        "--resume-arg=--wandb-mode=online",
    ]


def test_committed_checkpoint_only(run):
    old = run / "checkpoints/000500"
    checkpoint(run, 1000, commit=False)
    assert recovery.latest_checkpoint(run) == old


def test_corrupt_committed_point_refused_instead_of_silent_rollback(run):
    latest = checkpoint(run, 1000)
    (latest / "training_state/optimizer_state.safetensors").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="No structurally complete"):
        recovery.latest_checkpoint(run)
    assert (run / "checkpoints/000500/training_state/optimizer_state.safetensors").exists()


@pytest.mark.parametrize(
    "name",
    [
        "training_state/rng_state.safetensors",
        "pretrained_model/policy_preprocessor.json",
        "pretrained_model/adapter_config.json",
    ],
)
def test_missing_recovery_piece_refused(run, name):
    (run / "checkpoints/000500" / name).unlink()
    with pytest.raises(ValueError, match="No structurally complete"):
        recovery.latest_checkpoint(run)


def test_step_mismatch_refused(run):
    (run / "checkpoints/000500/training_state/training_step.json").write_text('{"step":499}')
    with pytest.raises(ValueError, match="No structurally complete"):
        recovery.latest_checkpoint(run)


def test_wrong_run_candidate_not_used(run):
    checkpoint(run, 1000)
    writer = run / "wandb/latest-run"
    writer.mkdir(parents=True)
    (writer / "run-other.wandb").touch()
    with pytest.raises(ValueError, match="identity changed"):
        recovery.latest_checkpoint(run)


def test_no_commit_pointer_refused(run):
    (run / "checkpoints/last").unlink()
    with pytest.raises(ValueError, match="No committed"):
        recovery.latest_checkpoint(run)


def test_last_pointer_outside_run_refused(run, tmp_path):
    last = run / "checkpoints/last"
    last.unlink()
    last.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Invalid last"):
        recovery.latest_checkpoint(run)


def test_cuda_failure_restarts_with_same_gpu_and_run_checkpoint(run):
    entry = fake_entry(run)
    result = subprocess.run(
        command(run, entry) + ["--", "--fresh=true"], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
    args = [json.loads(line) for line in (run / "args.jsonl").read_text().splitlines()]
    assert args[0] == ["--fresh=true"]
    assert args[1] == [
        f"--resume-checkpoint={run}/checkpoints/000500",
        "--gpu-id=0,1,2,3",
        "--wandb-mode=online",
    ]
    assert "--fresh=true" not in args[1]


def test_repeated_failure_at_same_checkpoint_is_bounded(run):
    result = subprocess.run(
        command(run, fake_entry(run, fail_count=100), max_restarts=2),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 1
    assert (run / "count").read_text() == "3"


@pytest.mark.parametrize(
    "advance_attempts, expected_attempts, expected_status",
    [
        ([1, 2, 3, 4, 5, 6], 7, 0),
        ([2, 4, 6], 7, 0),
        ([1, 2], 5, 1),
        ([], 4, 1),
    ],
)
def test_durable_progress_resets_budget(run, advance_attempts, expected_attempts, expected_status):
    entry = fake_entry(run, fail_count=6)
    worker = run / "worker.py"
    worker.write_text(
        worker.read_text().replace(
            "log=root/f'attempt{n}.log'",
            "import shutil\n"
            f"if n in {advance_attempts!r}:\n"
            " last=root/'checkpoints/last'\n"
            " old=last.resolve()\n"
            " step=int(old.name)+500\n"
            " new=old.parent/f'{step:06d}'\n"
            " shutil.copytree(old,new)\n"
            " (new/'training_state/training_step.json').write_text(json.dumps({'step':step}))\n"
            " last.unlink(); last.symlink_to(new.name)\n"
            "log=root/f'attempt{n}.log'",
        )
    )
    result = subprocess.run(command(run, entry), capture_output=True, text=True, timeout=10)
    assert result.returncode == expected_status, result.stderr
    assert int((run / "count").read_text()) == expected_attempts
    events = [json.loads(line) for line in (run / "cuda_recovery_events.jsonl").read_text().splitlines()]
    if expected_status:
        assert events[-1]["stop_reason"] == "no_checkpoint_progress"
    else:
        assert len(events) == 6  # More than three total restarts, then normal completion.


def test_uncommitted_newer_directories_do_not_reset_budget(run):
    checkpoint(run, 1000, commit=False)
    result = subprocess.run(command(run, fake_entry(run, fail_count=10)), capture_output=True, timeout=10)
    assert result.returncode == 1
    assert (run / "count").read_text() == "4"


@pytest.mark.parametrize(
    "error",
    ["ValueError: bad config", "CUDA out of memory", "FileNotFoundError: dataset missing", "NCCL timeout"],
)
def test_non_whitelisted_errors_never_retry(run, error):
    result = subprocess.run(
        command(run, fake_entry(run, error=error)), capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 1
    assert (run / "count").read_text() == "1"


@pytest.mark.parametrize("status", [0, 130, 143])
def test_success_and_operator_exit_do_not_restart(run, status):
    result = subprocess.run(
        command(run, fake_entry(run, exit_code=status)), capture_output=True, text=True, timeout=10
    )
    assert result.returncode == status
    assert (run / "count").read_text() == "1"


def test_no_checkpoint_does_not_start_from_zero(run):
    (run / "checkpoints/last").unlink()
    result = subprocess.run(command(run, fake_entry(run)), capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert (run / "count").read_text() == "1"


def test_cluster_snapshot_includes_untracked_recovery_entrypoint():
    repo = MODULE.parent.parent
    source = (repo / "training_plan/cluster.sh").read_text()
    body = source.split("snapshot_file_list() {", 1)[1].split("\n}\n", 1)[0]
    command = (
        'repo_root="$1"; training_jobs_rel=training_plan/training_jobs.json; snapshot_file_list() {'
        + body
        + "\n}; snapshot_file_list"
    )
    result = subprocess.run(["bash", "-c", command, "bash", str(repo)], capture_output=True, check=True)
    assert b"training_plan/cuda_recovery.py" in result.stdout.split(b"\0")


def test_updated_objective_requires_a_new_checkpoint(run):
    result = subprocess.run(
        command(run, fake_entry(run)) + ["--minimum-checkpoint-step=501"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert "explicitly updated" in result.stderr
    assert (run / "count").read_text() == "1"


def test_adopt_actual_child_across_bash_exec(run):
    entry = fake_entry(run)
    import shlex

    initial_log = run / "attempt1.log"
    supervisor_cmd = command(run, entry) + ["--initial-pid", "$pid", "--initial-log", str(initial_log)]
    quoted = " ".join('"$pid"' if arg == "$pid" else shlex.quote(arg) for arg in supervisor_cmd)
    result = subprocess.run(
        ["bash", "-c", f"setsid bash {shlex.quote(str(entry))} & pid=$!; exec {quoted}"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert (run / "count").read_text() == "2"


def test_signal_stops_worker_without_restart(run):
    entry = run / "long.sh"
    entry.write_text('echo $$ > "' + str(run / "worker_pid") + '"\nexec sleep 100\n')
    process = subprocess.Popen(command(run, entry), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 5
    while not (run / "worker_pid").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert (run / "worker_pid").exists()
    pid = int((run / "worker_pid").read_text())
    process.send_signal(signal.SIGTERM)
    process.communicate(timeout=5)
    assert process.returncode == 143
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_disabling_restart_still_propagates_error(run):
    result = subprocess.run(
        command(run, fake_entry(run), max_restarts=0), capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 1
    assert (run / "count").read_text() == "1"


def test_duplicate_supervisor_refused(run):
    with (run.parent / ("." + run.name + ".cuda_recovery.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run(command(run, fake_entry(run)), capture_output=True, text=True, timeout=5)
    assert result.returncode == 2
    assert not (run / "count").exists()


def test_fresh_supervisor_does_not_precreate_worker_output(tmp_path):
    run = tmp_path / "fresh"
    entry = tmp_path / "fresh.sh"
    entry.write_text('test ! -e "' + str(run) + '" || exit 99\nmkdir "' + str(run) + '"\n')
    result = subprocess.run(command(run, entry), capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert run.is_dir()


def test_supervisor_does_not_bypass_existing_output_guard(tmp_path):
    run = tmp_path / "existing"
    run.mkdir()
    marker = run / "user-data"
    marker.write_text("preserve")
    entry = tmp_path / "guard.sh"
    entry.write_text('test ! -e "' + str(run) + '" || exit 99\n')
    result = subprocess.run(command(run, entry), capture_output=True, text=True, timeout=5)
    assert result.returncode == 99
    assert marker.read_text() == "preserve"


def test_real_shell_entrypoint_exec_adoption_and_resume(run, tmp_path):
    repo = tmp_path / "repo"
    (repo / "training_plan").mkdir(parents=True)
    shutil.copy2(MODULE, repo / "training_plan/cuda_recovery.py")
    shutil.copy2(MODULE.parent.parent / "train_vla_pi05.sh", repo / "train_vla_pi05.sh")
    (repo / "src").symlink_to(MODULE.parent.parent / "src", target_is_directory=True)
    config = run / "checkpoints/000500/pretrained_model/train_config.json"
    payload = json.loads(config.read_text())
    payload["policy"] = {}
    config.write_text(json.dumps(payload))
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "python").symlink_to(sys.executable)
    fake_entry(run)
    worker = run / "worker.py"
    worker.write_text(
        worker.read_text().replace(
            "import json,sys",
            "import json,sys,time; time.sleep(2.5); print('CUDA error: an illegal instruction was encountered')",
        )
    )
    accelerate = runtime / "accelerate"
    accelerate.write_text(f'#!/bin/bash\nexec {sys.executable} -u {worker} "$@"\n')
    accelerate.chmod(0o755)
    env = {
        **os.environ,
        "LEROBOT_TRAIN_FOREGROUND": "true",
        "TRAIN_CUDA_MAX_NO_PROGRESS_RESTARTS": "2",
        "TRAIN_CUDA_RETRY_DELAY_SECONDS": "0",
        "VLA_STORAGE_ROOT": str(tmp_path),
        "LEROBOT_RUNTIME_BIN": str(runtime),
    }
    env.pop("LEROBOT_CUDA_RECOVERY_CHILD", None)
    result = subprocess.run(
        [
            "bash",
            str(repo / "train_vla_pi05.sh"),
            f"--resume-checkpoint={run}/checkpoints/000500",
            "--gpu-id=0,1,2,3",
            "--wandb-mode=online",
            "--steps=120000",
            "--seed=1234",
            "--num-workers=2",
            "--log-freq=7",
            "--save-freq=1000",
            "--wandb-project=fixture-project",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (run / "count").read_text() == "2"
    assert '"action": "restart"' in result.stdout
    attempts = [json.loads(line) for line in (run / "args.jsonl").read_text().splitlines()]
    assert "--steps=120000" in attempts[1]
    for argument in [
        "--seed=1234",
        "--num_workers=2",
        "--log_freq=7",
        "--save_freq=1000",
        "--wandb.project=fixture-project",
    ]:
        assert argument in attempts[1]

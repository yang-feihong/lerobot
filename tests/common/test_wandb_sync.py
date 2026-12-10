import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from lerobot.common import wandb_sync
from lerobot.common.wandb_utils import WandBLogger


@pytest.mark.parametrize("required,expected", [("false", 0), ("true", 1)])
def test_proxy_outage_does_not_gate_training_but_explicit_probe_is_strict(required, expected):
    source = (Path(__file__).parents[2] / "training_plan/cluster.sh").read_text()
    definition = (
        "ensure_wandb_proxy() {" + source.split("ensure_wandb_proxy() {", 1)[1].split("\n}", 1)[0] + "\n}"
    )
    script = (
        """set -e
node_profile() { ssh_host=test; }
python3() { return 1; }
CLUSTER_WANDB_PROXY_ENABLED=true
CLUSTER_SSH_CONFIG=/unused
CLUSTER_WANDB_PROXY_LOCAL_PORT=18000
CLUSTER_WANDB_PROXY_REMOTE_PORT=18001
plan_dir=/unused
"""
        + definition
        + "\nensure_wandb_proxy node "
        + required
        + "\necho training-may-start\n"
    )
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert result.returncode == expected
    assert ("training-may-start" in result.stdout) == (expected == 0)


def test_upload_retry_never_deletes_journal(tmp_path, monkeypatch):
    calls = []

    def session(*args):
        calls.append(True)
        if len(calls) == 1:
            raise TimeoutError()

    monkeypatch.setattr(wandb_sync, "upload_session", session)
    monkeypatch.setattr(wandb_sync.time, "sleep", lambda seconds: None)
    import wandb

    monkeypatch.setattr(wandb, "teardown", lambda: None)
    connection = wandb_sync.connect(tmp_path / "journal.sqlite3")
    add(connection, "log", {"optimizer_step": 42})
    connection.close()
    wandb_sync.upload_pending(tmp_path)
    assert len(calls) == 2
    connection = wandb_sync.connect(tmp_path / "journal.sqlite3")
    assert connection.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1


class FakeSDK:
    def __init__(self):
        self.logs = []
        self.metrics = []
        self.updates = []
        self.config = SimpleNamespace(update=lambda **kw: self.updates.append(kw))

    def define_metric(self, **kwargs):
        self.metrics.append(kwargs)

    def log(self, data, **kwargs):
        self.logs.append((data, kwargs))


def add(connection, kind, payload):
    with connection:
        connection.execute("INSERT INTO events(kind,payload) VALUES (?,?)", (kind, json.dumps(payload)))


@pytest.mark.parametrize("correct_identity", [True, False])
def test_native_sdk_history_import_preserves_values_range_and_is_idempotent(tmp_path, correct_identity):
    wandb = pytest.importorskip("wandb")
    native = tmp_path / "native"
    native.mkdir()
    wandb.init(id="original", project="native-import-test", mode="offline", dir=str(native))
    for step in [34000, 35000, 35500]:
        wandb.log({"optimizer_step": step, "overview/train_loss": 0.25, "overview/val_loss": 0.5}, step=step)
    wandb.finish()
    source = next((native / "wandb/latest-run").glob("run-*.wandb"))
    root = tmp_path / "queue"
    root.mkdir()
    connection = wandb_sync.connect(root / "journal.sqlite3")
    wandb_sync.write_meta(connection, "init", {"id": "original" if correct_identity else "wrong"})
    if not correct_identity:
        with pytest.raises(ValueError, match="different run"):
            wandb_sync.import_native_history(root, source, 34550, 35500)
        assert connection.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
        return
    result = wandb_sync.import_native_history(root, source, 34550, 35500)
    assert result["imported"] == 2
    assert (result["first_step"], result["last_step"]) == (35000, 35500)
    again = wandb_sync.import_native_history(root, source, 34550, 35500)
    assert again["imported"] == 0 and again["already_imported"] == 2
    values = [
        json.loads(row[0]) for row in connection.execute("SELECT payload FROM events ORDER BY sequence")
    ]
    assert [value["optimizer_step"] for value in values] == [35000, 35500]
    assert all(value["overview/train_loss"] == 0.25 and value["overview/val_loss"] == 0.5 for value in values)
    assert all("_step" not in value for value in values)


@pytest.mark.parametrize("verified", [False, True])
def test_sidecar_backfills_after_writer_exits_and_skips_verified_runs(tmp_path, monkeypatch, verified):
    queue = tmp_path / "training-run/wandb_sync"
    queue.mkdir(parents=True)
    connection = wandb_sync.connect(queue / "journal.sqlite3")
    add(connection, "log", {"optimizer_step": 42})
    if verified:
        wandb_sync.write_meta(connection, "last_verified_upload", {"sequence": 1})
    connection.close()
    started = []
    # A watcher launched with `python -m ...` runs as __main__; child workers
    # must still use the importable module name rather than `-m __main__`.
    monkeypatch.setattr(wandb_sync, "__name__", "__main__")
    monkeypatch.setattr(wandb_sync.subprocess, "Popen", lambda command, **kwargs: started.append(command))

    def stop(seconds):
        raise StopIteration

    monkeypatch.setattr(wandb_sync.time, "sleep", stop)
    with pytest.raises(StopIteration):
        wandb_sync.watch_runs(tmp_path)
    assert bool(started) is not verified
    if started:
        assert started[0][1:3] == ["-m", "lerobot.common.wandb_sync"]


def test_reconnect_skips_acknowledged_logs_but_replays_definitions(tmp_path):
    connection = wandb_sync.connect(tmp_path / "journal.sqlite3")
    add(connection, "metric", {"name": "overview/*", "step_metric": "optimizer_step"})
    add(connection, "config", {"d": {"runtime": True}, "allow_val_change": True})
    add(connection, "log", {"optimizer_step": 42010, "overview/train_loss": 0.1})
    add(connection, "log", {"optimizer_step": 42020, "overview/train_loss": 0.2})
    sdk = FakeSDK()
    cursor, count = wandb_sync.replay_events(sdk, connection, 0, 100, 3)
    assert (cursor, count) == (4, 4)
    assert len(sdk.metrics) == 1 and len(sdk.updates) == 1
    assert sdk.logs == [
        ({"optimizer_step": 42020, "overview/train_loss": 0.2}, {"step": 104, "commit": True})
    ]


def test_failed_upload_keeps_durable_events_for_retry(tmp_path):
    path = tmp_path / "journal.sqlite3"
    connection = wandb_sync.connect(path)
    add(connection, "log", {"optimizer_step": 42})
    sdk = FakeSDK()
    sdk.log = lambda *a, **k: (_ for _ in ()).throw(TimeoutError())
    with pytest.raises(TimeoutError):
        wandb_sync.replay_events(sdk, connection, 0, 0, -1)
    connection.close()
    reopened = wandb_sync.connect(path)
    recovered = FakeSDK()
    wandb_sync.replay_events(recovered, reopened, 0, 0, -1)
    assert recovered.logs[0][0]["optimizer_step"] == 42


@pytest.mark.parametrize("sdk_reports_step", [0, 42200])
def test_migrated_run_uses_persistent_offset_not_optimizer_step(tmp_path, sdk_reports_step):
    connection = wandb_sync.connect(tmp_path / "journal.sqlite3")
    wandb_sync.write_meta(
        connection, "init", {"id": "stable", "project": "project", "entity": None, "tags": []}
    )
    wandb_sync.write_meta(connection, "finished", {"exit_code": 0})
    add(connection, "log", {"optimizer_step": 42010})
    sdk = FakeSDK()
    sdk.run = SimpleNamespace(step=sdk_reports_step, tags=(), entity="entity", project="project", id="stable")
    sdk.Settings = lambda **kw: kw
    sdk.init = lambda **kw: None
    sdk.finish = lambda **kw: None
    sdk.Api = lambda **kw: SimpleNamespace(
        run=lambda path: SimpleNamespace(
            summary={"_step": max([entry[1]["step"] for entry in sdk.logs] or [max(42199, sdk.run.step - 1)])}
        )
    )
    wandb_sync.upload_session(sdk, connection, tmp_path)
    assert wandb_sync.read_meta(connection, "cloud_step_offset") == 42200
    assert sdk.logs[0][1]["step"] == 42201
    assert sdk.logs[0][0]["optimizer_step"] == 42010
    sdk.run.step = 42202
    sdk.logs.clear()
    wandb_sync.upload_session(sdk, connection, tmp_path)
    assert sdk.logs == []


def test_actual_sdk_training_starts_without_network_and_journals(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setattr(
        wandb_sync.LocalWandB,
        "_start_uploader",
        lambda self: setattr(self, "uploader", SimpleNamespace(poll=lambda: None)),
    )
    wandb_cfg = SimpleNamespace(
        mode="online",
        project="offline-regression",
        entity=None,
        notes=None,
        tags=[],
        add_tags=False,
        run_id="localtest123",
        resume_training_run=True,
        disable_artifact=True,
    )
    cfg = SimpleNamespace(
        is_reward_model_training=False,
        seed=1000,
        dataset=None,
        env=None,
        policy=SimpleNamespace(type="pi05"),
        wandb=wandb_cfg,
        resume=True,
        output_dir=tmp_path,
        job_name="local-only-test",
        to_dict=lambda: {"test": True},
    )
    logger = WandBLogger(cfg)
    logger.update_config({"runtime/foo": 42})
    logger.log_grouped_dict({"overview/train_loss": 0.1}, step=42010)
    recorder = logger._local_recorder
    snapshot = tmp_path / "video.bin"
    snapshot.write_bytes(b"original-media")
    saved = recorder.snapshot(snapshot)
    snapshot.unlink()
    assert __import__("pathlib").Path(saved).read_bytes() == b"original-media"
    logger.close()
    from wandb.proto.wandb_internal_pb2 import Record
    from wandb.sdk.internal.datastore import DataStore

    binary = next((tmp_path / "wandb/latest-run").glob("run-*.wandb"))
    store = DataStore()
    store.open_for_scan(str(binary))
    ids = []
    rows = []
    while (payload := store.scan_data()) is not None:
        record = Record()
        record.ParseFromString(payload)
        if record.WhichOneof("record_type") == "run":
            ids.append(record.run.run_id)
        if record.WhichOneof("record_type") == "history":
            rows.append(
                {v.key or "/".join(v.nested_key): json.loads(v.value_json) for v in record.history.item}
            )
    assert ids == ["localtest123"]
    assert any(row.get("optimizer_step") == 42010 for row in rows)
    connection = wandb_sync.connect(tmp_path / "wandb_sync/journal.sqlite3")
    assert wandb_sync.read_meta(connection, "finished") == {"exit_code": 0}
    assert any(kind == "log" for (kind,) in connection.execute("SELECT kind FROM events"))

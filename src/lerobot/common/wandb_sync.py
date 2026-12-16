"""Durable local W&B journal with a separate, retrying native-online uploader."""

import atexit
import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from pathlib import Path

MODULE = "lerobot.common.wandb_sync"


def import_native_history(root, source, min_step, max_step):
    """Import a frozen native SDK log without changing its optimizer-step axis.

    Only history is imported: old config, summary and exit records must not
    overwrite the currently running training job. Repeating an import of the
    same immutable file is safe. Never use this on a file still being written.
    """
    from wandb.proto.wandb_internal_pb2 import Record
    from wandb.sdk.internal.datastore import DataStore

    if not 0 <= min_step < max_step:
        raise ValueError("Expected a nonnegative, increasing optimizer-step range")
    before = source.stat()
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    selected = []
    run_ids = set()
    store = DataStore()
    store.open_for_scan(str(source))
    index = 0
    try:
        while (payload := store.scan_data()) is not None:
            index += 1
            record = Record()
            record.ParseFromString(payload)
            kind = record.WhichOneof("record_type")
            if kind == "run":
                run_ids.add(record.run.run_id)
            if kind != "history":
                continue
            data = {
                item.key or "/".join(item.nested_key): json.loads(item.value_json)
                for item in record.history.item
            }
            step = data.get("optimizer_step")
            if isinstance(step, int | float) and min_step < step <= max_step:
                # The uploader assigns a fresh monotonic event cursor. Keep
                # original metric values, physical optimizer step and times.
                data.pop("_step", None)
                selected.append((index, data))
    finally:
        store.close()
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Native W&B file changed during import; freeze it first")
    connection = connect(root / "journal.sqlite3")
    try:
        identity = read_meta(connection, "init")
        if not identity or run_ids != {identity["id"]}:
            raise ValueError("Native W&B history belongs to a different run")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS native_imports (source_hash TEXT NOT NULL, "
            "record_index INTEGER NOT NULL, journal_sequence INTEGER NOT NULL, "
            "PRIMARY KEY(source_hash,record_index))"
        )
        imported = 0
        with connection:
            for index, data in selected:
                if connection.execute(
                    "SELECT 1 FROM native_imports WHERE source_hash=? AND record_index=?", (digest, index)
                ).fetchone():
                    continue
                cursor = connection.execute(
                    "INSERT INTO events(kind,payload) VALUES ('log',?)", (json.dumps(data),)
                )
                connection.execute(
                    "INSERT INTO native_imports VALUES (?,?,?)", (digest, index, cursor.lastrowid)
                )
                imported += 1
        return {
            "source": str(source),
            "sha256": digest,
            "run_id": identity["id"],
            "imported": imported,
            "already_imported": len(selected) - imported,
            "first_step": min((data["optimizer_step"] for _, data in selected), default=None),
            "last_step": max((data["optimizer_step"] for _, data in selected), default=None),
        }
    finally:
        connection.close()


def connect(path):
    connection = sqlite3.connect(path, timeout=30)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS events (sequence INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, payload TEXT NOT NULL)"
    )
    return connection


def read_meta(connection, key):
    row = connection.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
    return None if row is None else json.loads(row[0])


def write_meta(connection, key, value):
    with connection:
        connection.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, json.dumps(value)))


def publish_finished(root, end):
    temporary = root / ("finished.json." + uuid.uuid4().hex)
    with temporary.open("w") as stream:
        json.dump(end, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, root / "finished.json")


def replay_events(wandb, connection, cursor, offset, acknowledged):
    # Release the SQLite read transaction before touching the network/SDK.
    events = connection.execute(
        "SELECT sequence,kind,payload FROM events WHERE sequence>? ORDER BY sequence LIMIT 200", (cursor,)
    ).fetchall()
    for sequence, kind, payload in events:
        data = json.loads(payload)
        if kind == "metric":
            wandb.define_metric(**data)
        elif kind == "config":
            wandb.config.update(**data)
        elif kind == "log" and sequence > acknowledged:
            wandb.log(data, step=offset + sequence, commit=True)
        elif kind == "video" and sequence > acknowledged:
            video = wandb.Video(data["path"], fps=data["fps"], format="mp4")
            wandb.log({data["key"]: video, data["axis"]: data["step"]}, step=offset + sequence, commit=True)
        elif kind == "artifact":
            artifact = wandb.Artifact(data["name"], type="model")
            for name, path in data["files"].items():
                artifact.add_file(path, name=name)
            wandb.log_artifact(artifact)
        elif kind not in {"metric", "config", "log", "video"}:
            raise ValueError("Unknown W&B journal event")
        cursor = sequence
    return cursor, len(events)


def upload_session(wandb, connection, root):
    args = read_meta(connection, "init")
    wandb.init(
        **args,
        dir=str(root / "online"),
        mode="online",
        resume="allow",
        settings=wandb.Settings(
            console="off",
            disable_code=True,
            disable_git=True,
            disable_job_creation=True,
            x_save_requirements=False,
            x_disable_stats=True,
        ),
    )
    wandb.run.tags = tuple(dict.fromkeys([*(wandb.run.tags or ()), *(args["tags"] or ())]))
    cloud_path = f"{wandb.run.entity}/{wandb.run.project}/{wandb.run.id}"
    # Some SDK versions expose run.step == 0 immediately after resume. Read
    # the server cursor too, or migrated runs silently reject lower steps.
    cloud_step = cloud_history_step(wandb, cloud_path)
    resumed_step = max(wandb.run.step, cloud_step + 1)
    offset = read_meta(connection, "cloud_step_offset")
    if offset is None:
        # A migrated native-online run already has its own _step history.
        # Persist one offset; all future retries can then reconcile from cloud.
        offset = resumed_step
        write_meta(connection, "cloud_step_offset", offset)
    acknowledged = resumed_step - 1 - offset
    cursor = 0
    last_progress = time.monotonic()
    next_check = last_progress + 60
    last_cloud_step = cloud_step
    while True:
        now = time.monotonic()
        if now >= next_check:
            actual_step = cloud_history_step(wandb, cloud_path)
            last_log = connection.execute(
                "SELECT MAX(sequence) FROM events WHERE sequence<=? AND kind IN ('log','video')",
                (cursor,),
            ).fetchone()[0]
            write_meta(
                connection,
                "upload_progress",
                {
                    "time": time.time(),
                    "acknowledged_sequence": actual_step - offset,
                    "enqueued_log_sequence": last_log,
                },
            )
            if actual_step > last_cloud_step or last_log is None or actual_step >= offset + last_log:
                last_progress = now
            elif now - last_progress >= 180:
                raise ConnectionError("W&B history upload stalled for 180 seconds; reconnecting")
            last_cloud_step = actual_step
            next_check = now + 60
        cursor, count = replay_events(wandb, connection, cursor, offset, acknowledged)
        if count:
            continue
        end = read_meta(connection, "finished")
        # A detached uploader may run in another VM/container where flock
        # visibility is not a trustworthy writer-liveness signal.
        if end is not None:
            wandb.finish(exit_code=end["exit_code"])
            last_log = connection.execute(
                "SELECT MAX(sequence) FROM events WHERE kind IN ('log','video')"
            ).fetchone()[0]
            if last_log is not None and cloud_history_step(wandb, cloud_path) < offset + last_log:
                raise ConnectionError("Cloud has not acknowledged the durable journal")
            write_meta(connection, "last_verified_upload", {"time": time.time(), "sequence": cursor})
            return
        time.sleep(2)


def cloud_history_step(wandb, cloud_path):
    run = wandb.Api(timeout=20).run(cloud_path)
    # Summary reducers can leave _step behind the committed history (notably
    # the final evaluation row). Only history is authoritative for replay.
    return int(run.lastHistoryStep)


def writer_alive(root):
    with (root / "writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def upload_pending(root):
    with (root / "uploader.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        import wandb

        connection = connect(root / "journal.sqlite3")
        while True:
            try:
                upload_session(wandb, connection, root)
                return
            except Exception as error:
                # Telemetry failure never propagates into a training worker.
                # Keep the journal, identity and cursor offset for the next try.
                print("W&B backfill retry: " + type(error).__name__, flush=True)
                with suppress(Exception):
                    wandb.teardown()
                time.sleep(60)


def watch_runs(root, run_names=None):
    """Run in the independent CPU backfill container, not a training worker."""
    if run_names is not None and (
        not run_names or any(not name or Path(name).name != name or name in {".", ".."} for name in run_names)
    ):
        raise ValueError("Expected an explicit list of immediate run directory names")
    while True:
        databases = (
            root.glob("*/wandb_sync/journal.sqlite3")
            if run_names is None
            else (root / name / "wandb_sync/journal.sqlite3" for name in run_names)
        )
        for database in databases:
            if not database.is_file():
                continue
            queue = database.parent
            try:
                # Do not even open an active queue's WAL from another kernel.
                marker = queue / "finished.json"
                if not marker.is_file():
                    continue
                end = json.loads(marker.read_text())
                with (queue / "uploader.lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                # Active WAL queues must stay in the writer's container.
                # Detached sidecars only read status and handle explicit ends.
                connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=30)
                try:
                    if read_meta(connection, "finished") != end or end is None:
                        continue
                    last = read_meta(connection, "last_verified_upload")
                    sequence = connection.execute("SELECT COALESCE(MAX(sequence),0) FROM events").fetchone()[
                        0
                    ]
                finally:
                    connection.close()
                if last is not None and last["sequence"] >= sequence and not writer_alive(queue):
                    continue
                with (queue / "uploader.log").open("a") as output:
                    subprocess.Popen(
                        [sys.executable, "-m", MODULE, str(queue)],
                        stdout=output,
                        stderr=subprocess.STDOUT,
                    )
            except (OSError, sqlite3.Error, ValueError) as error:
                print("W&B journal backfill pending: " + type(error).__name__, flush=True)
        time.sleep(60)


class LocalWandB:
    """The trainer writes only local records; only the uploader accesses W&B."""

    def __init__(self, wandb, log_dir, init_args):
        self.wandb = wandb
        self.root = Path(log_dir) / "wandb_sync"
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "online").mkdir(exist_ok=True)
        self.writer_lock = (self.root / "writer.lock").open("a")
        fcntl.flock(self.writer_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (self.root / "finished.json").unlink(missing_ok=True)
        self.connection = connect(self.root / "journal.sqlite3")
        journal_args = {
            key: value for key, value in init_args.items() if key not in {"dir", "mode", "resume", "settings"}
        }
        previous = read_meta(self.connection, "init")
        if previous is not None and any(
            previous[key] != journal_args[key] for key in ("id", "project", "entity")
        ):
            raise ValueError("W&B journal identity differs from training run")
        write_meta(self.connection, "init", journal_args)
        write_meta(self.connection, "finished", None)
        self.closed = False
        # Keep standard offline .wandb files and latest-run identity as well.
        wandb.init(**{**init_args, "mode": "offline", "resume": None})
        self._start_uploader()
        atexit.register(self.close)

    def _start_uploader(self):
        env = {
            key: value for key, value in os.environ.items() if key not in {"_WANDB_SERVICE", "WANDB_SERVICE"}
        }
        env["CUDA_VISIBLE_DEVICES"] = ""
        with (self.root / "uploader.log").open("a") as output:
            self.uploader = subprocess.Popen(
                [sys.executable, "-m", MODULE, str(self.root)],
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )

    def record(self, kind, payload):
        with self.connection:
            self.connection.execute(
                "INSERT INTO events(kind,payload) VALUES (?,?)", (kind, json.dumps(payload))
            )
        if self.uploader.poll() is not None:
            self._start_uploader()

    def snapshot(self, path):
        source = Path(path)
        destination = self.root / "media" / uuid.uuid4().hex / source.name
        destination.parent.mkdir(parents=True)
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)
        return str(destination)

    def close(self, success=False):
        if self.closed:
            return
        self.wandb.finish()
        write_meta(self.connection, "finished", {"exit_code": 0 if success else 1})
        self.closed = True
        self.connection.close()
        publish_finished(self.root, {"exit_code": 0 if success else 1})
        self.writer_lock.close()


if __name__ == "__main__":
    if sys.argv[1] == "--import-native":
        print(
            json.dumps(
                import_native_history(
                    Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
                )
            )
        )
    elif sys.argv[1] == "--watch-root":
        watch_runs(Path(sys.argv[2]))
    elif sys.argv[1] == "--watch-runs":
        watch_runs(Path(sys.argv[2]), sys.argv[3:])
    else:
        upload_pending(Path(sys.argv[1]))

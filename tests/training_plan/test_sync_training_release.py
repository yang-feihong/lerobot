import importlib.util
from pathlib import Path
import sys
import unittest
import tempfile
import inspect
import shutil
import json
import subprocess
from unittest.mock import patch

PLAN = Path(__file__).resolve().parents[2] / "training_plan"
sys.path.insert(0, str(PLAN))
spec = importlib.util.spec_from_file_location("sync_training_release", PLAN / "sync_training_release.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ParallelUploadTests(unittest.TestCase):
    def test_parallel_reuse_preserves_each_target_and_rejects_existing_corruption(self):
        program = inspect.getsource(module.main).split('r"""', 1)[1].split('"""', 1)[0]
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            minimal = base / "minimal"
            video = minimal / "accepted/videos/source.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"shared verified bytes")
            root = base / "release"
            identity = {"size": video.stat().st_size, "sha256": module.digest_file(video)}
            videos = {f"videos/camera-{i % 2}/file-{i}.mp4": identity for i in range(24)}
            payload = dict(root=str(root), training=str(base / "training"),
                           reuse_roots=[str(minimal)], videos=videos)
            for expected_linked, expected_existing in ((24, 0), (0, 24)):
                result = subprocess.run([sys.executable, "-c", program], input=json.dumps(payload),
                                        text=True, capture_output=True, check=True)
                report = json.loads(result.stdout)
                self.assertEqual(report["linked"], expected_linked)
                self.assertEqual(report["existing"], expected_existing)
                self.assertEqual(report["missing"], [])
                self.assertTrue(all((root / relative).samefile(video) for relative in videos))
            bad = dict(identity, sha256="0" * 64)
            payload["videos"] = {relative: bad for relative in videos}
            result = subprocess.run([sys.executable, "-c", program], input=json.dumps(payload),
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Existing destination video differs", result.stderr)
            self.assertEqual(video.read_bytes(), b"shared verified bytes")

    def test_parallel_receiver_checks_all_assets_and_cleans_partials_only_after_success(self):
        program = inspect.getsource(module.main).split('r"""', 2)[2].split('"""', 1)[0]
        for corruption in ("asset", "video", "size", None):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                files, videos = {}, {}
                for relative, data in (("meta/a.json", b"asset-a"), ("meta/b.json", b"asset-b"),
                                       *((f"videos/file-{i}.mp4", f"video-{i}".encode()) for i in range(12))):
                    path = root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    if relative.endswith(".mp4"):
                        videos[relative] = dict(size=len(data), sha256=module.digest_file(path))
                    else:
                        files[relative] = module.digest_file(path)
                partials = []
                for relative in ("meta/a.json", "videos/file-11.mp4"):
                    target = root / relative
                    partial = target.parent / ".rsync-partial" / target.name
                    partial.parent.mkdir(exist_ok=True)
                    partial.write_bytes(b"old partial")
                    partials.append(partial)
                if corruption == "asset":
                    (root / "meta/b.json").write_bytes(b"changed")
                elif corruption == "video":
                    (root / "videos/file-11.mp4").write_bytes(b"broken11")
                elif corruption == "size":
                    (root / "videos/file-11.mp4").write_bytes(b"short")
                result = subprocess.run([sys.executable, "-c", program],
                                        input=json.dumps(dict(root=str(root), files=files, videos=videos)),
                                        text=True, capture_output=True)
                if corruption is None:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(json.loads(result.stdout)["verified"])
                    self.assertTrue(all(not path.exists() for path in partials))
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertTrue(all(path.exists() for path in partials))

    def test_remote_reuse_links_verified_minimal_video_without_upload(self):
        # Execute the exact receiver program embedded in main, on a temporary filesystem.
        program = inspect.getsource(module.main).split('r"""', 1)[1].split('"""', 1)[0]
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            minimal = base / "minimal_simulation"
            dataset = minimal / "accepted"
            video = dataset / "videos" / "source.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"accepted video bytes")
            (minimal / "alias").symlink_to(dataset, target_is_directory=True)
            root = base / "release_history" / "new"
            training = base / "training"
            identity = {"size": video.stat().st_size, "sha256": module.digest_file(video)}
            payload = dict(root=str(root), training=str(training), reuse_roots=[str(minimal)],
                           videos={"videos/reindexed.mp4": identity})
            result = subprocess.run([sys.executable, "-c", program], input=json.dumps(payload),
                                    text=True, capture_output=True, check=True)
            report = json.loads(result.stdout)
            self.assertEqual(report["missing"], [])
            self.assertEqual(report["linked"], 1)
            self.assertTrue((root / "videos/reindexed.mp4").samefile(video))
            # Same byte length is not enough; mismatching SHA must be uploaded.
            payload["root"] = str(base / "release_history" / "different")
            payload["videos"]["videos/reindexed.mp4"]["sha256"] = "0" * 64
            result = subprocess.run([sys.executable, "-c", program], input=json.dumps(payload),
                                    text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)["missing"], ["videos/reindexed.mp4"])

    def test_sender_avoids_full_video_checksum_prescan_but_forces_selected_files(self):
        text = inspect.getsource(module.main)
        self.assertNotIn('"--checksum"', text)
        self.assertIn('"--ignore-times"', text)

    @unittest.skipUnless(shutil.which("rsync"), "requires the host rsync executable")
    def test_release_symlink_upload_copies_content_not_local_only_link(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "release", root / "remote"
            source.mkdir(); destination.mkdir()
            payload = root / "accepted-video.mp4"
            payload.write_bytes(b"accepted video content")
            (source / "video.mp4").symlink_to(payload)
            (destination / "video.mp4").symlink_to("/nonexistent/local-only/video.mp4")
            text = inspect.getsource(module.main)
            assert '"--copy-links"' in text
            module.upload_files(["rsync", "-a", "--copy-links", "--files-from=-",
                                 str(source) + "/", str(destination) + "/"],
                                ["video.mp4"], {}, 1)
            self.assertFalse((destination / "video.mp4").is_symlink())
            self.assertEqual((destination / "video.mp4").read_bytes(), payload.read_bytes())

    def test_expected_digest_skips_local_rehash_but_never_accepts_invalid_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "video.mp4"
            path.write_bytes(b"video")
            expected = {"size": 5, "sha256": module.digest_file(path)}
            with patch.object(module, "digest_file", side_effect=AssertionError("must reuse proven digest")):
                self.assertEqual(module.expected_video_identity(path, 5, expected), expected)
                for invalid in ({"size": 4, "sha256": expected["sha256"]},
                                {"size": 5, "sha256": "not-a-digest"}):
                    with self.assertRaises(ValueError):
                        module.expected_video_identity(path, 5, invalid)

    def test_every_file_has_exactly_one_sender(self):
        files = [f"videos/episode-{i:06d}.mp4" for i in range(101)]
        for workers in (1, 4, 16, 32):
            with self.subTest(workers=workers), patch.object(module.subprocess, "run") as run, \
                    patch.object(module.time, "sleep"):
                module.upload_files(["rsync"], files, {}, workers)
                received = [name for call in run.call_args_list
                            for name in call.kwargs["input"].splitlines()]
                self.assertCountEqual(received, files)
                self.assertEqual(len(received), len(set(received)))
                self.assertTrue(all(c.kwargs["check"] for c in run.call_args_list))

    def test_duplicates_are_rejected(self):
        with self.assertRaises(ValueError):
            module.upload_files(["rsync"], ["x", "x"], {}, 4)

    def test_transfer_failure_propagates(self):
        with patch.object(module.subprocess, "run", side_effect=RuntimeError("failed")):
            with self.assertRaises(RuntimeError):
                module.upload_files(["rsync"], ["x", "y"], {}, 2)

    def test_transient_connection_failure_is_retried(self):
        failure = module.subprocess.CalledProcessError(255, ["rsync"])
        with patch.object(module.subprocess, "run", side_effect=[failure, None]) as run, \
                patch.object(module.time, "sleep"):
            module.upload_files(["rsync"], ["x"], {}, 1)
            self.assertEqual(run.call_count, 2)


if __name__ == "__main__":
    unittest.main()

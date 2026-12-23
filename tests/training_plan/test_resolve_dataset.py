import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PLAN = Path(__file__).resolve().parents[2] / "training_plan"
sys.path.insert(0, str(PLAN))
import dataset_release as releases

spec = importlib.util.spec_from_file_location("tested_resolve_dataset", PLAN / "resolve_dataset.py")
resolver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resolver)


class ResolutionIntegrityTests(unittest.TestCase):
    def test_cli_hashes_release_once_and_still_rejects_changed_assets(self):
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as temporary:
                datasets = Path(temporary)
                training = datasets / "training"
                training.mkdir()
                inputs = {"request": {"recipe": "sample"}}
                artifact = releases.digest(inputs)
                root = datasets / "release_history/sample" / artifact
                (root / "data").mkdir(parents=True)
                (root / "meta").mkdir()
                payload = b"accepted numeric training bytes"
                numeric = root / "data/file.parquet"
                numeric.write_bytes(payload)
                (root / "meta/semantic_views.json").write_text("{}")
                receipt = dict(format=releases.FORMAT, status="READY", inputs=inputs,
                               artifact_id=artifact, assets=releases.asset_identity(root))
                (root / releases.RECEIPT).write_text(json.dumps(receipt))
                location = "../release_history/sample/" + artifact
                (training / "releases.json").write_text(json.dumps({"artifacts": {artifact: location}}))
                if corrupt:
                    numeric.write_bytes(b"x" * len(payload))
                output = io.StringIO()
                with patch.object(sys, "argv", ["resolve_dataset.py", "--task", "job",
                                                "--datasets-root", str(datasets), "--format-lines"]), \
                        patch.object(resolver, "load_plan", return_value={}), \
                        patch.object(resolver, "request_for_job", return_value={"recipe": "sample"}), \
                        patch.object(resolver, "resolve_task", return_value={"dataset_artifact_id": artifact}), \
                        patch.object(resolver, "validate_sidecar") as sidecar, \
                        patch.object(releases, "asset_identity", wraps=releases.asset_identity) as identities, \
                        contextlib.redirect_stdout(output):
                    if corrupt:
                        with self.assertRaisesRegex(ValueError, "Published training assets changed"):
                            resolver.main()
                        sidecar.assert_not_called()
                        self.assertEqual(output.getvalue(), "")
                    else:
                        resolver.main()
                        sidecar.assert_called_once_with({}, "job", root / "meta/semantic_views.json")
                        self.assertEqual(output.getvalue().splitlines(),
                                         [str(root), str(root / "meta/semantic_views.json"), artifact])
                    self.assertEqual(identities.call_count, 1)


if __name__ == "__main__":
    unittest.main()

"""Mount-revision proofs remain part of immutable release integrity checks."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'training_plan'))
from dataset_release import FORMAT, RECEIPT, asset_identity, digest, sha256, verify_release


def test_revision_proof_is_hashed_and_missing_or_changed_proof_rejected(tmp_path):
    (tmp_path / 'meta').mkdir()
    (tmp_path / 'diagnostics').mkdir()
    (tmp_path / 'meta/info.json').write_text('{}')
    proof = tmp_path / 'diagnostics/mount_metadata_revision.json'
    assert 'diagnostics/mount_metadata_revision.json' not in asset_identity(tmp_path)['files']
    proof.write_text('{"evidence":"confirmed"}')
    assets = asset_identity(tmp_path)
    assert assets['files']['diagnostics/mount_metadata_revision.json'] == sha256(proof)
    inputs = {'request': {'recipe': 'real'}}
    (tmp_path / RECEIPT).write_text(json.dumps({'format': FORMAT, 'status': 'READY',
        'artifact_id': digest(inputs), 'inputs': inputs, 'assets': assets}))
    verify_release(tmp_path)
    proof.write_text('{"evidence":"changed"}')
    with pytest.raises(ValueError, match='assets changed'):
        verify_release(tmp_path)
    proof.unlink()
    with pytest.raises(ValueError, match='assets changed'):
        verify_release(tmp_path)

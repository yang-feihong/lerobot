"""Recording-keyed command-space fallback metadata; never rewrite observations."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

MOUNT_DELTA_KEY = "observation.ee_reference_mount_delta"
LEGACY_FALLBACK = "physical_state_v0"
SOURCE_FALLBACK = "supervision_mount_v1"


def command_space_state(measured, roll_pitch, mount_delta):
    """Change only installation translation, using the SAME trunk attitude as FK.

    Both commands and measured poses already use the configured tool axes.
    Rz is absent in the existing height-invariant frame.
    """
    if measured.shape[-1] != 9 or roll_pitch.shape != (*measured.shape[:-1], 2) or mount_delta.shape != (*measured.shape[:-1], 3):
        raise ValueError("Command reference geometry shape mismatch")
    roll, pitch = roll_pitch.unbind(-1)
    dx, dy, dz = mount_delta.unbind(-1)
    cy, sy, cz, sz = torch.cos(roll), torch.sin(roll), torch.cos(pitch), torch.sin(pitch)
    y = cy * dy - sy * dz
    z = sy * dy + cy * dz
    shift = torch.stack((cz * dx + sz * z, y, -sz * dx + cz * z), dim=-1)
    return torch.cat((measured[..., :6], measured[..., 6:] + shift), dim=-1)


class EpisodeCommandReference:
    def __init__(self, dataset):
        root = Path(dataset.root)
        path = root / "meta/arm_mounts.json"
        payload = path.read_bytes()
        self.metadata_sha256 = hashlib.sha256(payload).hexdigest()
        data = json.loads(payload)
        if (data["contract"] != "b2_z1.recording_mounts.v1" or data["units"] != "m"
                or data["mount_frame"] != "trunk" or data["height_invariant_origin_m"] != [.22, 0., .7]):
            raise ValueError("Unsupported command reference mount metadata")
        manifest = json.loads((root / "diagnostics/conversion_manifest.json").read_text())
        selected = set(dataset.episodes if dataset.episodes is not None else range(dataset.meta.total_episodes))
        self.deltas = {}
        for key, record in manifest["bags"].items():
            if record.get("status") != "done" or int(record["episode_index"]) not in selected:
                continue
            geometry = data["recordings"][key]
            # Published recordings may carry geometry only in the keyed sidecar.
            # If the manifest duplicates it, both declarations must agree.
            if record.get("arm_geometry") is not None and geometry != record["arm_geometry"]:
                raise ValueError(f"Command reference geometry provenance mismatch: {key}")
            collection = np.asarray(geometry["collection_ik_mount_position_m"], dtype=np.float32)
            derived = np.asarray(geometry["derived_mount_position_m"], dtype=np.float32)
            if collection.shape != (3,) or derived.shape != (3,) or not np.isfinite([collection, derived]).all():
                raise ValueError(f"Invalid command reference geometry: {key}")
            ep = int(record["episode_index"])
            delta = collection - derived
            if ep in self.deltas and not np.array_equal(self.deltas[ep], delta):
                raise ValueError(f"Contradictory command reference geometry for episode {ep}")
            self.deltas[ep] = delta
        if set(self.deltas) != selected:
            raise ValueError("Command reference geometry must cover every selected episode")

    def sample(self, item, episode):
        item[MOUNT_DELTA_KEY] = torch.from_numpy(self.deltas[int(episode)].copy())
        return item


def configure_command_reference(dataset, config):
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    if not isinstance(config, PI05Config):
        return
    if (config.ee_reference_fallback == SOURCE_FALLBACK
            and config.z1_action_representation == "ee_state_delta"
            and config.ee_supervision_source == "recorded_action"):
        if not hasattr(dataset, "reader"):
            raise ValueError("Recording-keyed EE reference requires the episode-aware non-streaming reader")
        dataset.reader.command_reference_adapter = EpisodeCommandReference(dataset)


def validate_checkpoint_reference(path, config):
    """V1 checkpoints must carry matching labels/statistics/processor provenance.

    Deployment cannot validate a training dataset on disk, but must not accept
    a relabelled old config paired with old normalization/processor files.
    """
    if config.ee_reference_fallback != SOURCE_FALLBACK or config.z1_action_representation != "ee_state_delta":
        return
    root = Path(path)
    stats = json.loads((root / "pi05_transformed_action_stats.json").read_text())
    if (stats["schema"].get("ee_reference_fallback") != SOURCE_FALLBACK
            or stats["schema"].get("ee_supervision_source") != config.ee_supervision_source):
        raise ValueError("Checkpoint statistics do not match EE reference fallback/source")
    if config.ee_supervision_source == "recorded_action":
        digest = stats["dataset"].get("command_reference_mounts_sha256", "")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Checkpoint lacks command reference mount provenance")
    steps = json.loads((root / "policy_preprocessor.json").read_text())["steps"]
    transforms = [s["config"] for s in steps if s.get("registry_name") == "pi05_action_representation_processor"]
    if len(transforms) != 1 or transforms[0].get("ee_reference_fallback") != SOURCE_FALLBACK:
        raise ValueError("Checkpoint processor does not match EE reference fallback")

"""Versioned EE-only input contract and content-identified legacy admission.

This module intentionally imports neither torch nor the training stack, so
checkpoint catalogs and native packaging can reject unsupported inputs early.
"""
import hashlib
import json
from pathlib import Path

LEGACY = "legacy_history"
EE_ONLY = "ee_reference_only_v1"


def reference_only(config):
    return (config.get("ee_reference_input_mode", LEGACY) if isinstance(config, dict)
            else getattr(config, "ee_reference_input_mode", LEGACY)) == EE_ONLY


def command_memory_enabled(config):
    enabled = (config.get("action_history_enabled", False) if isinstance(config, dict)
               else getattr(config, "action_history_enabled", False))
    return bool(enabled or reference_only(config))


def command_lookup_frames(config):
    return 1 if reference_only(config) else config.state_num_frames - 1


def legacy_identity(config, metadata):
    return hashlib.sha256(json.dumps([config, metadata], sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def assert_policy_inference_supported(config):
    path = getattr(config, "_inference_checkpoint_path", None) or getattr(config, "pretrained_path", None)
    if path is not None and (Path(path)/"config.json").is_file():
        saved = json.loads((Path(path)/"config.json").read_text())
        if reference_only(saved) and not reference_only(config):
            raise ValueError("An EE-reference-only checkpoint cannot infer with a legacy input protocol")
        if command_memory_enabled(saved) and not command_memory_enabled(config):
            raise ValueError("Checkpoint requires its versioned EE/command input protocol")
        if reference_only(config):
            if not reference_only(saved) and saved.get("action_history_enabled", False):
                if getattr(config, "_ee_reference_migration_source", None) == str(Path(path)):
                    return  # Explicitly validated training-only migration.
                raise ValueError("Old checkpoint cannot infer with EE-only inputs before explicit migration training")
        if not command_memory_enabled(config):
            return
        assert_checkpoint_inference_supported(path)


def is_reference_only_migration(saved, current):
    """Only the input/reference contract may change; every other field stays strict."""
    import copy
    old, new = copy.deepcopy(saved), copy.deepcopy(current)
    previous = old["memory"]["action_history"]
    updated = new["memory"]["action_history"]
    if updated.get("input_mode") != EE_ONLY or not previous.get("enabled"):
        return False
    for key in ("feature_names", "projection_input_dim", "ee_semantics", "source_representation"):
        if previous.get(key) != updated.get(key):
            return False
    old["memory"]["action_history"] = updated
    return old == new


def assert_checkpoint_inference_supported(path):
    """Old full-command weights are migration sources, not EE-only models.

Admission uses frozen content identities, never dates, paths, or current defaults.
No-history checkpoints retain their existing independent deployment contracts.
"""
    root = Path(path)
    config = json.loads((root / "config.json").read_text())
    if not command_memory_enabled(config):
        return
    metadata = json.loads((root / "pi05_deployment_metadata.json").read_text())
    assert_inference_contract_supported(config, metadata)
    if reference_only(config):
        stats = json.loads((root / "pi05_transformed_action_stats.json").read_text())
        steps = json.loads((root / "policy_preprocessor.json").read_text())["steps"]
        splits = [step["config"] for step in steps if step.get("registry_name") == "pi05_split_action_history_processor"]
        if (stats["schema"].get("ee_reference_input_mode") != EE_ONLY
                or len(splits) != 1 or splits[0].get("ee_reference_input_mode") != EE_ONLY
                or splits[0].get("history_length") != 1):
            raise ValueError("EE-reference-only checkpoint requires matching trained statistics and processors")


def assert_inference_contract_supported(config, metadata):
    """Identical admission for raw checkpoints and sealed native packages."""
    if config.get("ee_reference_input_mode", LEGACY) == EE_ONLY:
        if metadata["memory"]["action_history"].get("input_mode") != EE_ONLY:
            raise ValueError("EE-reference-only config requires matching saved deployment metadata; relabelling an old checkpoint is unsupported")
        return
    if not config.get("action_history_enabled", False):
        return
    approved = json.loads(Path(__file__).with_name("legacy_command_checkpoints.json").read_text())
    if legacy_identity(config, metadata) not in {signature for values in approved.values() for signature in values}:
        raise ValueError(
            "Unsupported historical full-command checkpoint for inference. Its input semantics are NOT "
            "EE-reference-only. Explicitly resume with --resume-ee-reference-only=true into a new run, "
            "then deploy a newly trained checkpoint. Renaming or zeroing its inputs without retraining is semantically incorrect."
        )

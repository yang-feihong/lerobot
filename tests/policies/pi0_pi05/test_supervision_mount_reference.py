"""CPU regression for recording-specific EE fallback (no policy/GPU loading)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Dataset
from scipy.spatial.transform import Rotation

from lerobot.utils.command_reference import EpisodeCommandReference, MOUNT_DELTA_KEY, command_space_state
from lerobot.policies.pi05.b2_action_transform import CONTROL_EXTENDED_DATASET_ACTION_NAMES, DATASET_ACTION_NAMES, action_schema_kwargs, b2_execution_action_names
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.processor_pi05 import Pi05ActionRepresentationProcessorStep, _action_history_steps, _ee_reference_kwargs
from lerobot.policies.pi05.transformed_action_stats import compute_transformed_action_stats, validate_transformed_action_stats
from lerobot.types import TransitionKey


def config_for(source="recorded_action", fallback="supervision_mount_v1", reference="previous_command"):
    config = PI05Config(device="cpu", state_action_encoding="continuous", state_num_frames=3,
                        action_history_enabled=True, action_history_feature_names=list(DATASET_ACTION_NAMES[:-1]),
                        action_history_ee_semantics="active_only_v1", z1_action_representation="ee_state_delta",
                        ee_delta_rotation_representation="rotvec", ee_delta_reference=reference,
                        ee_supervision_source=source, ee_reference_fallback=fallback,
                        ee_delta_supervision_mode="active_only",
                        chunk_size=2, n_action_steps=2)
    config.dataset_state_feature_names = [f"s{i}" for i in range(58)]
    config.dataset_state_feature_names[0:2] = ["b2_trunk_roll", "b2_trunk_pitch"]
    config.dataset_state_feature_names[12] = "arm_gripper_feedback"
    config.dataset_action_feature_names = list(CONTROL_EXTENDED_DATASET_ACTION_NAMES)
    config.ee_state_anchor_indices = list(range(49, 58))
    config.action_dt_seconds = .02
    config.control_frequency_hz = 50.
    config.state_history_frame_stride = 2
    config.io_schema_resolved = True
    config.action_feature_names = b2_execution_action_names(list(DATASET_ACTION_NAMES), **action_schema_kwargs(config))
    return config


def metadata(root, delta=(-.06, 0., .03)):
    (root / "meta").mkdir(exist_ok=True)
    (root / "diagnostics").mkdir(exist_ok=True)
    derived = [.28, 0., .14]
    geometry = {"collection_ik_mount_position_m": (np.array(derived) + delta).tolist(),
                "derived_mount_position_m": derived}
    payload = {"contract": "b2_z1.recording_mounts.v1", "units": "m", "mount_frame": "trunk",
               "height_invariant_origin_m": [.22, 0., .7], "recordings": {"recording": geometry}}
    (root / "meta/arm_mounts.json").write_text(json.dumps(payload))
    (root / "diagnostics/conversion_manifest.json").write_text(json.dumps({"bags": {
        "recording": {"status": "done", "episode_index": 0, "arm_geometry": geometry}}}))


def test_tilt_transform_matches_independent_rotation_and_keeps_rotation():
    generator = torch.Generator().manual_seed(7)
    state = torch.randn(100, 9, generator=generator, dtype=torch.float64)
    rp = torch.randn(100, 2, generator=generator, dtype=torch.float64)
    delta = torch.randn(100, 3, generator=generator, dtype=torch.float64)
    result = command_space_state(state, rp, delta)
    expected = Rotation.from_euler("xyz", np.c_[rp.numpy(), np.zeros(100)]).apply(delta.numpy())
    np.testing.assert_allclose((result[:, 6:] - state[:, 6:]).numpy(), expected, atol=1e-14)
    assert torch.equal(result[:, :6], state[:, :6])
    assert torch.equal(command_space_state(state, rp, delta * 0), state)


@pytest.mark.parametrize("source", ["recorded_action", "control_action"])
@pytest.mark.parametrize("reference", ["previous_command", "current_state"])
@pytest.mark.parametrize("mode", ["valid", "startup", "inactive", "reset"])
def test_training_only_changes_fallback(source, reference, mode):
    config = config_for(source, reference=reference)
    raw = torch.zeros(1, 4, 25)
    raw[..., 5:11] = raw[..., 16:22] = torch.tensor([1., 0., 0., 0., 1., 0.])
    raw[..., 11] = torch.tensor([.1, .2, .4, .5])
    raw[..., 22] = torch.tensor([.6, .7, .8, .9])
    state = torch.zeros(1, 3, 58)
    state[..., 49:55] = torch.tensor([1., 0., 0., 0., 1., 0.])
    state[..., 55] = .3
    pad = torch.zeros(1, 4, dtype=torch.bool)
    if mode == "startup":
        pad[:, :2] = True
    if mode in {"inactive", "reset"}:
        raw[:, :2, 3 if mode == "inactive" else 4] = 1.

    def run(fallback):
        config.ee_reference_fallback = fallback
        transition = {TransitionKey.ACTION: raw, TransitionKey.OBSERVATION: {
            "observation.state": state, MOUNT_DELTA_KEY: torch.tensor([[-.06, 0., .03]])},
            TransitionKey.COMPLEMENTARY_DATA: {"action_is_pad": pad}}
        split, _ = _action_history_steps(config, None)
        transition = split(transition)
        step = Pi05ActionRepresentationProcessorStep(dt=.02, z1_representation="ee_state_delta",
            ee_delta_rotation_representation="rotvec", ee_supervision_source=source, state_history_length=3,
            ee_state_anchor_indices=tuple(range(49, 58)), **_ee_reference_kwargs(config))
        step.record_reference_anchor = True
        result = step(transition)
        anchor = result[TransitionKey.COMPLEMENTARY_DATA]["ee_reference_anchor"]
        column = 11 if source == "recorded_action" else 22
        torch.testing.assert_close(result[TransitionKey.ACTION][..., 8], raw[:, 2:, column] - anchor[:, None, 6])
        if fallback == "supervision_mount_v1" and source == "recorded_action":
            assert MOUNT_DELTA_KEY not in result[TransitionKey.OBSERVATION]
        assert torch.equal(result[TransitionKey.OBSERVATION]["observation.state"], state)
        return result[TransitionKey.ACTION]

    legacy, fixed = run("physical_state_v0"), run("supervision_mount_v1")
    difference = fixed - legacy
    expected = torch.zeros_like(difference)
    if source == "recorded_action" and (mode != "valid" or reference == "current_state"):
        expected[..., 8:11] = torch.tensor([.06, 0., -.03])
    torch.testing.assert_close(difference, expected)


@pytest.mark.parametrize("source", ["recorded_action", "control_action"])
@pytest.mark.parametrize("reference", ["current_state", "previous_command"])
def test_statistics_share_training_fallback_and_reject_stale_cache(tmp_path, source, reference):
    config = config_for(source, reference=reference)
    actions = np.zeros((8, 25), dtype=np.float32)
    states = np.zeros((8, 58), dtype=np.float32)
    actions[:, 5:11] = actions[:, 16:22] = states[:, 49:55] = [1, 0, 0, 0, 1, 0]
    actions[:, 11] = np.arange(8) * .1 + 1
    actions[:, 22] = np.arange(8) * .2 + 2
    actions[2:5, 3] = 1
    states[:, :2] = [.25, -.2]
    metadata(tmp_path)
    dataset = SimpleNamespace(episodes=[0], hf_dataset=Dataset.from_dict({"action": actions.tolist(),
        "observation.state": states.tolist(), "frame_index": list(range(8)), "episode_index": [0] * 8}),
        meta=SimpleNamespace(fps=50., features={"action": {"names": config.dataset_action_feature_names},
            "observation.state": {"shape": [58], "names": config.dataset_state_feature_names}}),
        root=tmp_path, repo_id="test/commands", num_frames=8, num_episodes=1)
    payload = compute_transformed_action_stats(dataset, config)
    validate_transformed_action_stats(payload, dataset, config)
    shift = Rotation.from_euler("xyz", [.25, -.2, 0]).apply([-.06, 0, .03])
    expected = []
    for start in range(7):
        visible = [i for i in (start-4, start-2) if i >= 0 and (actions[i, 3:5] < .5).all()]
        column = 11 if source == "recorded_action" else 22
        anchor = shift[0] if source == "recorded_action" else 0.
        if reference == "previous_command" and visible:
            anchor = actions[visible[-1], column]
        if actions[start, 3] < .5:
            expected.append(actions[start, column] - anchor)
        if actions[start+1, 3] < .5:
            expected.append(actions[start+1, column] - anchor)
    index = config.action_feature_names.index("height_invariant_ee_delta_x")
    assert payload["stats"]["action"]["mean"][index] == pytest.approx(np.mean(expected), abs=1e-6)
    if source == "recorded_action":
        payload["dataset"]["command_reference_mounts_sha256"] = "wrong"
        with pytest.raises(ValueError, match="metadata changed"):
            validate_transformed_action_stats(payload, dataset, config)
    config.ee_reference_fallback = "physical_state_v0"
    with pytest.raises(ValueError, match="fallback semantics"):
        validate_transformed_action_stats(payload, dataset, config)


def test_geometry_must_be_recording_keyed_and_complete(tmp_path):
    metadata(tmp_path)
    dataset = SimpleNamespace(root=tmp_path, episodes=[0])
    adapter = EpisodeCommandReference(dataset)
    torch.testing.assert_close(adapter.sample({}, 0)[MOUNT_DELTA_KEY], torch.tensor([-.06, 0., .03]))
    dataset.episodes = [0, 1]
    with pytest.raises(ValueError, match="every selected episode"):
        EpisodeCommandReference(dataset)
    dataset.episodes = [0]
    manifest_path = tmp_path / "diagnostics/conversion_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["bags"]["recording"]["arm_geometry"]["derived_mount_position_m"] = [0, 0, 0]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="provenance mismatch"):
        EpisodeCommandReference(dataset)


@pytest.mark.parametrize("manifest_declaration", ["missing", "null"])
def test_published_sidecar_geometry_does_not_require_manifest_duplication(tmp_path, manifest_declaration):
    metadata(tmp_path)
    path = tmp_path / "diagnostics/conversion_manifest.json"
    manifest = json.loads(path.read_text())
    if manifest_declaration == "missing":
        del manifest["bags"]["recording"]["arm_geometry"]
    else:
        manifest["bags"]["recording"]["arm_geometry"] = None
    path.write_text(json.dumps(manifest))
    original = {p: p.read_bytes() for p in (path, tmp_path / "meta/arm_mounts.json")}
    adapter = EpisodeCommandReference(SimpleNamespace(root=tmp_path, episodes=[0]))
    torch.testing.assert_close(adapter.sample({}, 0)[MOUNT_DELTA_KEY], torch.tensor([-.06, 0., .03]))
    assert all(p.read_bytes() == payload for p, payload in original.items())


def test_missing_recording_geometry_is_not_inferred(tmp_path):
    metadata(tmp_path)
    path = tmp_path / "meta/arm_mounts.json"
    payload = json.loads(path.read_text())
    payload["recordings"].clear()
    path.write_text(json.dumps(payload))
    with pytest.raises(KeyError, match="recording"):
        EpisodeCommandReference(SimpleNamespace(root=tmp_path, episodes=[0]))


def test_new_and_legacy_contract_roundtrip(tmp_path):
    from lerobot.configs.policies import PreTrainedConfig
    legacy = config_for(fallback="physical_state_v0")
    assert "ee_reference_fallback" not in legacy.deployment_metadata()["action"]
    config = config_for()
    config._save_pretrained(tmp_path)
    restored = PreTrainedConfig.from_pretrained(tmp_path)
    assert restored.ee_reference_fallback == "supervision_mount_v1"
    assert restored.deployment_metadata()["action"]["ee_live_position_frame"] == "physical_live_v1"
    value = json.loads((tmp_path / "config.json").read_text())
    value.pop("ee_reference_fallback")
    (tmp_path / "config.json").write_text(json.dumps(value))
    assert PreTrainedConfig.from_pretrained(tmp_path).ee_reference_fallback == "physical_state_v0"


def test_missing_recording_geometry_is_not_silently_assumed():
    config = config_for(reference="current_state")
    step = Pi05ActionRepresentationProcessorStep(dt=.02, z1_representation="ee_state_delta",
        ee_state_anchor_indices=tuple(range(49, 58)), ee_supervision_source="recorded_action",
        state_history_length=3, **_ee_reference_kwargs(config))
    with pytest.raises(ValueError, match="mount provenance"):
        step({TransitionKey.ACTION: torch.zeros(1, 2, 25),
              TransitionKey.OBSERVATION: {"observation.state": torch.zeros(1, 3, 58)}})


def test_evaluator_history_sidecar_is_for_evaluated_dataset(tmp_path, monkeypatch):
    from lerobot.scripts.openloop_vla_eval import _history_reset_presets
    import lerobot.datasets.reset_presets as module
    from lerobot.policies.pi05.action_history import RESET_TARGET_NAMES
    config = config_for()
    config.action_history_feature_names = list(DATASET_ACTION_NAMES[:-1]) + list(RESET_TARGET_NAMES)
    dataset = SimpleNamespace(root=tmp_path / "dataset")
    (dataset.root / "meta").mkdir(parents=True)
    sidecar = dataset.root / "meta/reset_presets.json"
    sidecar.touch()
    calls = []
    def load(path, catalog, **kwargs):
        calls.append((path, kwargs))
        return "catalog"
    monkeypatch.setattr(module, "ResetPresetCatalog", load)
    assert _history_reset_presets(dataset, config, tmp_path / "model") == "catalog"
    assert calls[-1] == (sidecar, {"dataset_root": dataset.root})
    explicit = tmp_path / "explicit.json"
    _history_reset_presets(dataset, config, tmp_path / "model", explicit)
    assert calls[-1][0] == explicit
    config.action_history_enabled = False
    assert _history_reset_presets(dataset, config, tmp_path / "model") is None


def test_new_checkpoint_rejects_mixed_stats_and_processor(tmp_path):
    from lerobot.utils.command_reference import validate_checkpoint_reference
    config = config_for()
    stats = {"schema": {"ee_reference_fallback": "supervision_mount_v1", "ee_supervision_source": "recorded_action"},
             "dataset": {"command_reference_mounts_sha256": "0" * 64}}
    path = tmp_path / "pi05_transformed_action_stats.json"
    path.write_text(json.dumps(stats))
    processor = tmp_path / "policy_preprocessor.json"
    processor.write_text(json.dumps({"steps": [{"registry_name": "pi05_action_representation_processor",
        "config": {"ee_reference_fallback": "supervision_mount_v1"}}]}))
    validate_checkpoint_reference(tmp_path, config)
    stats["schema"].pop("ee_reference_fallback")
    path.write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="statistics"):
        validate_checkpoint_reference(tmp_path, config)
    stats["schema"]["ee_reference_fallback"] = "supervision_mount_v1"
    path.write_text(json.dumps(stats))
    processor.write_text(json.dumps({"steps": []}))
    with pytest.raises(ValueError, match="processor"):
        validate_checkpoint_reference(tmp_path, config)


def test_hot_swap_identity_keeps_legacy_default_but_separates_v1(tmp_path):
    from lerobot.scripts.pi05_vla_server import _checkpoint_hot_swap_signature
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        root.mkdir()
        for name in ("config.json", "adapter_config.json", "pi05_deployment_metadata.json",
                     "policy_preprocessor.json", "policy_postprocessor.json"):
            (root / name).write_text("{}")
    (second / "config.json").write_text(json.dumps({"ee_reference_fallback": "physical_state_v0"}))
    assert _checkpoint_hot_swap_signature(first) == _checkpoint_hot_swap_signature(second)
    (second / "config.json").write_text(json.dumps({"ee_reference_fallback": "supervision_mount_v1"}))
    assert _checkpoint_hot_swap_signature(first) != _checkpoint_hot_swap_signature(second)


@pytest.mark.parametrize("fallback", ["physical_state_v0", "supervision_mount_v1"])
@pytest.mark.parametrize("history_valid", [False, True])
def test_live_encode_decode_uses_current_mount_without_training_shift(fallback, history_valid):
    from lerobot.scripts.pi05_vla_server import AsyncRTCPolicy
    from lerobot.policies.pi05.b2_action_transform import absolute_ee_pose_to_reference_delta, ee_reference_delta_to_absolute
    policy = AsyncRTCPolicy.__new__(AsyncRTCPolicy)
    policy.policy = SimpleNamespace(config=config_for(fallback=fallback))
    policy.z1_action_representation = "ee_state_delta"
    policy.ee_delta_reference = "previous_command"
    policy.ee_history_anchor_indices = tuple(range(9))
    actual = np.array([1., 0., 0., 0., 1., 0., .3, -.2, .15], dtype=np.float32)
    command = actual.copy()
    command[6:] += [.01, .02, -.03]
    packet = SimpleNamespace(actual_ee_state=actual, prepared_action_history=command[None],
        prepared_action_history_is_pad=np.array([not history_valid]),
        prepared_action_history_feature_is_pad=np.zeros((1, 9), dtype=bool))
    kind, anchor = policy._ee_anchor(packet)
    np.testing.assert_array_equal(anchor, command if history_valid else actual)
    assert kind == ("history_ee_command" if history_valid else "actual_ee_state")
    target = torch.tensor(actual)[None, None].repeat(1, 2, 1)
    target[..., 6:] += torch.tensor([.08, .01, .02])
    reference = torch.tensor(anchor)[None]
    encoded = absolute_ee_pose_to_reference_delta(target, reference, rotation_representation="rotvec")
    torch.testing.assert_close(ee_reference_delta_to_absolute(encoded, reference, rotation_representation="rotvec"), target)
    # Live controller commands and feedback use the same installation: zero
    # mount shift even when historical training recordings had a 6 cm offset.
    torch.testing.assert_close(command_space_state(reference, torch.zeros(1, 2), torch.zeros(1, 3)), reference)

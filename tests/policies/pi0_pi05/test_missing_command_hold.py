"""Legacy factual missing history is not silently rewritten during loading."""

import torch

from lerobot.policies.pi05.action_history import RESET_HISTORY_KEY, action_history_schema, command_reference_anchor
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.processor_pi05 import OBS_ACTION_HISTORY, _action_history_steps
from lerobot.types import TransitionKey


def test_only_entirely_missing_history_is_filled_before_normalization():
    cfg = PI05Config(device="cpu", state_action_encoding="continuous", action_history_enabled=True,
                     dataset_state_feature_names=["arm_gripper_feedback"])
    names, indices, _ = action_history_schema(cfg)
    split, _ = _action_history_steps(cfg, None)
    raw = torch.randn(3, split.history_length + split.target_length, 25)
    raw[:, :split.history_length, 3:5] = 0
    raw[2, :split.history_length, 3] = 1  # Real inactive history must remain factual.
    original = raw.clone()
    pad = torch.zeros(raw.shape[:2], dtype=torch.bool)
    pad[0, :split.history_length] = True
    pad[1, :split.history_length - 1] = True
    states = torch.tensor([[[-.7]], [[-.3]], [[-.9]]])
    result = split({TransitionKey.ACTION: raw, TransitionKey.OBSERVATION: {
        "observation.state": states,
        RESET_HISTORY_KEY: torch.zeros(3, split.history_length, 6),
    }, TransitionKey.COMPLEMENTARY_DATA: {
        "action_is_pad": pad,
        RESET_HISTORY_KEY + "_is_pad": torch.ones(3, split.history_length, dtype=torch.bool),
    }})
    history = result[TransitionKey.OBSERVATION][OBS_ACTION_HISTORY]
    extra = result[TransitionKey.COMPLEMENTARY_DATA]
    valid = ~extra[OBS_ACTION_HISTORY + "_is_pad"]
    torch.testing.assert_close(history[0, :, :15], original[0, :split.history_length, list(indices[:15])])
    assert not valid[0].any()
    assert torch.equal(valid[1:], ~pad[1:, :split.history_length])
    torch.testing.assert_close(history[1:, :, :15], original[1:, :split.history_length, list(indices[:15])])
    ee = [i for i, name in enumerate(names) if name.startswith("height_invariant_ee_")]
    feature_pad = extra[OBS_ACTION_HISTORY + "_feature_is_pad"]
    assert feature_pad[0, -1, -6:].all()
    state_pose = torch.randn(3, 9)
    anchor = command_reference_anchor(state_pose, history[..., ee], valid & ~feature_pad[..., ee].any(-1))
    torch.testing.assert_close(anchor[0], state_pose[0])
    torch.testing.assert_close(result[TransitionKey.ACTION], original[:, split.history_length:])
    torch.testing.assert_close(raw, original)
    assert torch.equal(extra["action_is_pad"], pad[:, split.history_length:])

"""Trigger semantics and controller regressions; no robot or trained actor needed."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from openpi.models.mode_vla_rl import MoDEVLAWithRLConfig
from openpi.policies.mode_vla_rl_policy import DecodeMoDERLActions
from openpi.policies.mode_vla_rl_policy import IMCopilotController
from openpi.training.mode_training_test import adapter
from openpi.training.mode_training_test import inputs
from scripts.train_mode_vla import load_config


def rl_adapter(**kwargs):
    return dataclasses.replace(adapter(), rl_control_key="control", rl_control_index=4, **kwargs)


def sample():
    return {
        **inputs(),
        "control": np.array([[0], [1], [1]], np.float32),
        "control_is_pad": np.array([False, False, True]),
    }


def test_c_is_a_target_not_state_and_never_delta_encoded():
    value = rl_adapter()(sample())
    np.testing.assert_array_equal(value["actions"][:, :4], [[1] * 4, [2] * 4, [2] * 4])
    np.testing.assert_array_equal(value["actions"][:, 4], [0, 1, 1])
    np.testing.assert_array_equal(value["state"], inputs()["q"])
    obs = inputs()
    del obs["targets"], obs["targets_is_pad"]
    inference = rl_adapter(for_inference=True)(obs)
    assert "actions" not in inference
    assert "action_valid_mask" not in inference
    for key in ("state", "force", "tactile"):
        np.testing.assert_array_equal(inference[key], value[key])


def test_legacy_pedal_threshold_is_explicit():
    value = sample()
    value["control"] = np.array([0, 19, 20], np.float32)
    with pytest.raises(ValueError, match="0/1"):
        rl_adapter()(value)
    np.testing.assert_array_equal(rl_adapter(rl_control_threshold=19)(value)["actions"][:, 4], [0, 0, 1])


@pytest.mark.parametrize("control", [np.array([0, np.nan, 1]), np.zeros((3, 2)), np.array([-1, 0, 1])])
def test_invalid_control_labels_fail(control):
    with pytest.raises(ValueError, match="RL control"):
        rl_adapter()({**sample(), "control": control})


def test_control_padding_and_residual_layout_are_checked():
    with pytest.raises(ValueError, match="padding"):
        rl_adapter()({**sample(), "control_is_pad": np.array([False, False, False])})
    with pytest.raises(ValueError, match="Residual indices"):
        MoDEVLAWithRLConfig(rl_control_index=62)


def test_decode_adds_request_state_to_joints_only_and_bounds_c():
    actions = np.zeros((3, 8), np.float32)
    actions[:, 4] = [-0.2, 0.6, 1.2]
    decoded = DecodeMoDERLActions(4, delta_actions=True)(
        {"actions": actions, "state": np.array([3, 4, 5, 6, 0, 0, 0, 0])}
    )
    np.testing.assert_array_equal(decoded["actions"][:, :4], [[3, 4, 5, 6]] * 3)
    np.testing.assert_allclose(decoded["rl_control"], [0, 0.6, 1])
    np.testing.assert_array_equal(decoded["raw_rl_control"], actions[:, 4])
    np.testing.assert_array_equal(actions[:, :4], np.zeros((3, 4)))


class Skill:
    def __init__(self):
        self.resets = []
        self.calls = []

    def reset(self, obs):
        self.resets.append(obs["tick"])

    def act(self, obs):
        self.calls.append(obs["tick"])
        return np.array([10 + obs["tick"], 20 + obs["tick"]])


def test_switch_uses_fresh_feedback_and_never_overwrites_other_joints():
    skill = Skill()
    controller = IMCopilotController(skill, rl_control_index=4, hand_indices=(1, 3))
    for tick, c in enumerate([0.5, 0.51, 1.0, 0.0, 1.0]):
        action = np.array([1, 2, 3, 4, c], np.float32)
        joints = controller.step(action, {"tick": tick})
        np.testing.assert_array_equal(joints[[0, 2]], [1, 3])
        np.testing.assert_array_equal(joints[[1, 3]], [10 + tick, 20 + tick] if c > 0.5 else [2, 4])
        np.testing.assert_array_equal(action[:4], [1, 2, 3, 4])
    assert skill.resets == [1, 4]
    assert skill.calls == [1, 2, 4]


def test_examples_share_training_semantics_except_trigger():
    base = Path(__file__).resolve().parents[3] / "examples/mode_vla"
    nonrl, rl = load_config(base / "train.json"), load_config(base / "train_rl.json")
    assert nonrl.name == "mode_vla"
    assert nonrl.model.hand_loss_weight == 1
    assert rl.name == "mode_vla_rl"
    assert rl.model.rl_control_index == 63
    assert rl.model.hand_loss_weight == nonrl.model.hand_loss_weight == 1.0
    assert rl.data.delta_actions == nonrl.data.delta_actions
    assert rl.data.rl_control_threshold is None

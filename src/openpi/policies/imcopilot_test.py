import numpy as np
import pytest
import torch

from openpi.policies.imcopilot import LegacyAppleRotationSkill


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, observation, history):
        self.inputs.append((observation.clone(), history.clone()))
        return torch.full((1, 22), 2.0, device=observation.device)


def setup():
    actor = Actor()
    skill = LegacyAppleRotationSkill(actor)
    center = ((skill.lower + skill.upper) / 2)[list(skill._TO_ROBOT)].numpy()  # noqa: SLF001
    observation = {"hand_joint_position": center, "fingertip_force": np.zeros((5, 3), np.float32)}
    observation["fingertip_force"][0, 0] = 3.0
    return skill, actor, observation


def test_history_force_order_and_relative_target_integration():
    skill, actor, obs = setup()
    with pytest.raises(RuntimeError, match="reset"):
        skill.act(obs)
    skill.reset(obs)
    first = skill.act(obs)
    assert actor.inputs[0][0].shape == (1, 192)
    assert actor.inputs[0][1].shape == (1, 30, 64)
    np.testing.assert_allclose(actor.inputs[0][0][0, 44:49].numpy(), [0, 0, 0, 0, 2])
    np.testing.assert_array_equal(actor.inputs[0][1][0, :, 49:].numpy(), np.zeros((30, 15)))
    # Actor returns 2, clipped to 1; targets integrate in radians by 1/24.
    np.testing.assert_allclose(first, obs["hand_joint_position"] + 1 / 24, rtol=1e-6)
    second = skill.act(obs)
    np.testing.assert_allclose(second, obs["hand_joint_position"] + 2 / 24, rtol=1e-6)
    # A new activation resets accumulated targets and the entire history.
    skill.reset(obs)
    np.testing.assert_allclose(skill.act(obs), first, rtol=1e-6)
    for _ in range(50):
        skill.act(obs)
    np.testing.assert_allclose(skill.targets.numpy(), skill.upper.numpy())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hand_joint_position", np.zeros(21)),
        ("fingertip_force", np.zeros((5, 6))),
        ("fingertip_force", np.full((5, 3), np.nan)),
    ],
)
def test_bad_observation_is_rejected(key, value):
    skill, _, obs = setup()
    with pytest.raises(ValueError, match=r"Expected|finite"):
        skill.reset({**obs, key: value})

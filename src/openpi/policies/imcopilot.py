"""Per-action arbitration between VLA joints and an independent hand skill."""

from typing import Protocol
import warnings

import numpy as np

from openpi.policies.apple_rotation_legacy import LegacyAppleRotationSkill

__all__ = ["HandSkill", "IMCopilotController", "LegacyAppleRotationSkill"]


def __getattr__(name):
    if name == "AppleRotationSkill":
        warnings.warn(
            "imcopilot.AppleRotationSkill is the retired 64-feature adapter; import LegacyAppleRotationSkill "
            "explicitly, or apple_rotation.AppleRotationSkill for the 67-feature student",
            DeprecationWarning,
            stacklevel=2,
        )
        return LegacyAppleRotationSkill
    raise AttributeError(name)


class HandSkill(Protocol):
    """An independently trained policy returning absolute hand targets.

    reset initializes its history/previous targets from the current observation
    on each VLA-to-RL transition. act reads a fresh observation every control tick.
    Observation mapping, ordering, units, limits and target integration belong to
    the skill adapter and must match that actor's training contract.
    """

    def reset(self, observation: dict) -> None: ...

    def act(self, observation: dict) -> np.ndarray: ...


_LEFT_HAND_INDICES = tuple(range(7, 29))


class IMCopilotController:
    """Paper's c > 0.5 switch, evaluated per executed action (not per chunk).

    Only selected hand coordinates are replaced; arms, other hand and motors
    retain the VLA prediction. This controller never sends a robot command.
    """

    def __init__(self, skill: HandSkill, *, rl_control_index=63, hand_indices=None):
        if hand_indices is None:
            if getattr(skill, "hand_side", None) == "right":
                raise ValueError("Specify hand_indices explicitly for a right-hand skill")
            hand_indices = _LEFT_HAND_INDICES
        if type(rl_control_index) is not int or rl_control_index < 1:
            raise ValueError("rl_control_index must follow the physical joints")
        if (
            not hand_indices
            or len(set(hand_indices)) != len(hand_indices)
            or any(type(i) is not int or not 0 <= i < rl_control_index for i in hand_indices)
        ):
            raise ValueError("hand_indices must be unique physical joint indices")
        self.skill = skill
        self.rl_control_index = rl_control_index
        self.hand_indices = tuple(hand_indices)
        self.rl_active = False

    def step(self, action, observation: dict):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.rl_control_index + 1,) or not np.isfinite(action).all():
            raise ValueError("Expected decoded physical joints followed by one finite trigger")
        control = float(action[self.rl_control_index])
        if not 0 <= control <= 1:
            raise ValueError("Decode and bound c to [0, 1] before executing")
        enabled = control > 0.5
        if enabled and not self.rl_active:
            self.skill.reset(observation)
        self.rl_active = enabled
        joints = action[: self.rl_control_index].copy()
        if enabled:
            hand = np.asarray(self.skill.act(observation), dtype=np.float32)
            if hand.shape != (len(self.hand_indices),) or not np.isfinite(hand).all():
                raise ValueError("Hand skill must return finite absolute targets for the selected joints")
            joints[list(self.hand_indices)] = hand
        return joints

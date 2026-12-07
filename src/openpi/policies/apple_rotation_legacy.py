"""Legacy 64-feature apple actor adapter. Incompatible with 67-feature students.

Left-hand rotation adapter extracted from the existing apple deployment code.

This is the observation/action adapter, NOT the PPO actor architecture or trainer.
Pass the original compatible trained student as policy(obs[1,192], history[1,30,64]).
No weights, reset trajectory, robot SDK, or automatic robot motion are included.
"""

import numpy as np
import torch


class LegacyAppleRotationSkill:
    """22-DoF Sharpa hand adapter implementing the HandSkill protocol.

    Observation keys: hand_joint_position [22] in robot-native order/radians,
    fingertip_force [5,3] ordered little/ring/middle/index/thumb, in the same
    physical units as the source actor's force measurements. The actor sees
    normalized positions, previous position targets, force magnitudes and zero
    contact positions; c is not part of its observation.
    """

    _TO_ROBOT = (4, 9, 14, 19, 21, 0, 5, 10, 15, 1, 6, 11, 16, 3, 8, 13, 18, 2, 7, 12, 17, 20)
    _TO_ISAAC = (5, 9, 17, 13, 0, 6, 10, 18, 14, 1, 7, 11, 19, 15, 2, 8, 12, 20, 16, 3, 21, 4)

    def __init__(self, policy: torch.nn.Module, *, device="cpu"):
        self.device = torch.device(device)
        self.policy = policy.to(self.device).eval()
        self.lower = (
            torch.tensor(
                [
                    -0.1745,
                    -0.1745,
                    0.0000,
                    -0.1745,
                    -0.1745,
                    -0.3491,
                    -0.3491,
                    -0.1745,
                    -0.3491,
                    -0.3491,
                    0.0000,
                    0.0000,
                    -0.3491,
                    0.0000,
                    -0.5236,
                    0.0000,
                    0.0000,
                    0.0000,
                    0.0000,
                    -0.3491,
                    0.0000,
                    0.0000,
                ],
                device=self.device,
            )
            * 0.9
        )
        self.upper = (
            torch.tensor(
                [
                    1.5708,
                    1.5708,
                    0.2618,
                    1.5708,
                    1.9199,
                    0.3491,
                    0.3491,
                    1.5708,
                    0.3491,
                    0.3491,
                    1.7453,
                    1.7453,
                    0.3491,
                    1.7453,
                    1.3963,
                    1.3963,
                    1.3963,
                    1.7453,
                    1.3963,
                    0.3491,
                    1.3963,
                    1.7453,
                ],
                device=self.device,
            )
            * 0.9
        )
        self.history = torch.zeros((80, 64), device=self.device)
        self.targets = None

    def _read(self, observation):
        joint = np.asarray(observation["hand_joint_position"], dtype=np.float32)
        force = np.asarray(observation["fingertip_force"], dtype=np.float32)
        if joint.shape != (22,) or force.shape != (5, 3):
            raise ValueError("Expected hand_joint_position [22] and fingertip_force [5,3]")
        if not np.isfinite(joint).all() or not np.isfinite(force).all():
            raise ValueError("Hand observations must be finite")
        q = torch.as_tensor(joint, device=self.device)[list(self._TO_ISAAC)]
        contacts = torch.linalg.vector_norm(torch.as_tensor(force, device=self.device), dim=-1).flip(0) / 1.5
        contacts = torch.where(contacts < 0.2, 0.0, contacts)
        return q, contacts

    def _frame(self, joint, contacts):
        normalized = (2 * joint - self.upper - self.lower) / (self.upper - self.lower)
        return torch.cat([normalized, self.targets, contacts, torch.zeros(15, device=self.device)])

    def reset(self, observation):
        joint, contacts = self._read(observation)
        self.targets = joint.clone()
        self.history[:] = self._frame(joint, contacts)

    def act(self, observation):
        if self.targets is None:
            raise RuntimeError("Call reset with the current hand state before invoking the rotation skill")
        joint, contacts = self._read(observation)
        self.history = torch.cat([self.history[1:], self._frame(joint, contacts)[None]], dim=0)
        with torch.no_grad():
            offsets = self.policy(self.history[-3:].reshape(1, 192), self.history[-30:][None])
        offsets = torch.as_tensor(offsets, device=self.device, dtype=torch.float32)
        if offsets.shape == (1, 22):
            offsets = offsets[0]
        if offsets.shape != (22,) or not torch.isfinite(offsets).all():
            raise ValueError("Rotation actor must return 22 finite relative joint offsets")
        targets = self.targets + offsets.clamp(-1, 1) / 24
        self.targets = torch.maximum(torch.minimum(targets, self.upper), self.lower)
        return self.targets[list(self._TO_ROBOT)].detach().cpu().numpy().copy()

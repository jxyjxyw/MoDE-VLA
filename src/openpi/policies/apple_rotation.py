"""67-feature apple student adapter for IMCopilot, without robot communication."""

import copy

import numpy as np
import torch


class AppleRotationSkill:
    """Right-hand student: SDK joint radians, fingertip forces and a unit axis.

    Supply hand_joint_position [22], rotation_axis [3] in the training world
    frame, and exactly one of: fingertip_force [5,3] in SDK little-to-thumb order,
    or policy_fingertip_force [5] already processed in thumb-to-pinky order.
    The caller owns control timing; metadata records the training control period.
    """

    hand_side = "right"

    def __init__(self, policy, metadata, *, device="cpu"):
        from rl_isaaclab.contracts import validate_metadata  # noqa: PLC0415

        self.metadata = copy.deepcopy(validate_metadata(metadata))
        self.device = torch.device(device)
        self.policy = policy.to(self.device).eval()
        self.lower = torch.tensor(self.metadata["joint_lower"], dtype=torch.float32, device=self.device)
        self.upper = torch.tensor(self.metadata["joint_upper"], dtype=torch.float32, device=self.device)
        self.sdk_order = self.metadata["sdk_order"]
        self.policy_order = np.argsort(self.sdk_order).tolist()
        self.control_dt = self.metadata["control_dt"]
        self.history = torch.zeros((1, 30, 67), device=self.device)
        self.target = torch.zeros(22, device=self.device)
        self.initialized = False

    @classmethod
    def from_checkpoint(cls, path, *, device="cpu", **kwargs):
        from rl_isaaclab.student import load_student  # noqa: PLC0415

        policy, metadata = load_student(path, device=device, **kwargs)
        return cls(policy, metadata, device=device)

    @classmethod
    def from_export(cls, path, *, device="cpu"):
        from rl_isaaclab.student import load_export  # noqa: PLC0415

        policy, metadata = load_export(path, device=device)
        return cls(policy, metadata, device=device)

    def _feedback(self, observation):
        positions = np.asarray(observation["hand_joint_position"], dtype=np.float32)
        axis = np.asarray(observation["rotation_axis"], dtype=np.float32)
        if positions.shape != (22,) or not np.isfinite(positions).all():
            raise ValueError("Expected 22 finite measured SDK joint angles in radians")
        if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1, atol=1e-4):
            raise ValueError("rotation_axis must be a finite unit 3-vector in the training world frame")
        raw, processed = "fingertip_force" in observation, "policy_fingertip_force" in observation
        if raw == processed:
            raise ValueError("Supply exactly one raw fingertip_force or processed policy_fingertip_force")
        if raw:
            force = np.asarray(observation["fingertip_force"], dtype=np.float32)
            if force.shape != (5, 3) or not np.isfinite(force).all():
                raise ValueError("Expected five finite raw SDK F6 force vectors [5,3]")
            force = np.linalg.norm(force, axis=-1)[::-1].copy() / np.float32(1.5)
            force[force < 0.2] = 0
        else:
            force = np.asarray(observation["policy_fingertip_force"], dtype=np.float32)
        if force.shape != (5,) or not np.isfinite(force).all() or (force < 0).any():
            raise ValueError("Expected five finite nonnegative policy force magnitudes")
        tensors = (positions[self.policy_order].copy(), force.copy(), axis.copy())
        return tuple(torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in tensors)

    def _frame(self, positions, force, axis):
        scaled = (2 * positions - self.upper - self.lower) / (self.upper - self.lower)
        return torch.cat((scaled, self.target, force, scaled.new_zeros(15), axis))

    @torch.inference_mode()
    def reset(self, observation):
        positions, force, axis = self._feedback(observation)
        # A VLA handoff starts at the current measured pose, not a stale target
        # or the standalone deploy launcher's preplanned grasp trajectory.
        self.target = positions.clone()
        self.history[:] = self._frame(positions, force, axis)
        self.initialized = True

    @torch.inference_mode()
    def act(self, observation):
        if not self.initialized:
            raise RuntimeError("Reset the student from measured feedback before activation")
        positions, force, axis = self._feedback(observation)
        self.history = self.history.roll(-1, dims=1)
        self.history[0, -1] = self._frame(positions, force, axis)
        action = self.policy(self.history[:, -3:].reshape(1, 201), self.history)
        if action.shape != (1, 22) or not action.isfinite().all():
            raise ValueError("Student must produce 22 finite relative joint actions")
        self.target = (self.target + action[0].clamp(-1, 1) * self.metadata["action_scale"]).clamp(
            self.lower, self.upper
        )
        return self.target[self.sdk_order].cpu().numpy().copy()

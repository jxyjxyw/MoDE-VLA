"""Generic observation/target adapter for user-supplied LeRobot datasets.

No robot SDK, raw-data conversion or episode annotation is included. Feature names and residual/action layouts are configured by the user.
"""

import dataclasses

import numpy as np

from openpi import transforms
from openpi.models import model as _model


@dataclasses.dataclass(frozen=True)
class MoDEInputs(transforms.DataTransformFn):
    action_dim: int
    action_horizon: int
    force_dim: int
    tactile_dim: int
    image_keys: tuple[str | None, ...]
    state_key: str = "observation.state"
    action_key: str = "action"
    force_key: str = "observation.force"
    tactile_key: str = "observation.tactile"
    delta_actions: bool = True
    min_action_dim: int = 1
    rl_control_key: str | None = None
    rl_control_index: int | None = None
    rl_control_threshold: float | None = None
    for_inference: bool = False
    expected_state_dim: int | None = None

    def __call__(self, data):
        state = np.asarray(data[self.state_key], dtype=np.float32)
        actions = None if self.for_inference else np.asarray(data[self.action_key], dtype=np.float32)
        force = np.asarray(data[self.force_key], dtype=np.float32)
        tactile = np.asarray(data[self.tactile_key], dtype=np.float32)
        if state.ndim != 1 or not 0 < state.size <= self.action_dim:
            raise ValueError(f"state must be a vector with at most {self.action_dim} dimensions, got {state.shape}")
        if self.expected_state_dim is not None and state.shape != (self.expected_state_dim,):
            raise ValueError("State dimension must match checkpoint statistics")
        if state.size < self.min_action_dim:
            raise ValueError("Residual action indices must refer to real dataset coordinates, not padding")
        if actions is not None and actions.shape != (self.action_horizon, state.size):
            raise ValueError(f"actions must have shape {(self.action_horizon, state.size)}, got {actions.shape}")
        if force.shape != (self.force_dim,) or tactile.shape != (self.tactile_dim,):
            raise ValueError(
                f"Expected force/tactile shapes {(self.force_dim,)}/{(self.tactile_dim,)}; "
                f"got {force.shape}/{tactile.shape}"
            )
        numeric = (state, force, tactile) + (() if actions is None else (actions,))
        if not all(np.isfinite(x).all() for x in numeric):
            raise ValueError("State, action, force and tactile must be finite")
        if not self.for_inference:
            padding_key = self.action_key + "_is_pad"
            if padding_key not in data:
                raise ValueError(f"LeRobot must provide {padding_key} for horizon boundary masking")
            padded = np.asarray(data[padding_key], dtype=np.bool_)
            if padded.shape != (self.action_horizon,):
                raise ValueError("Action padding mask must match action_horizon")
        images, masks = {}, {}
        for canonical, key in zip(_model.IMAGE_KEYS, self.image_keys, strict=True):
            if key is None:
                images[canonical] = np.zeros((*_model.IMAGE_RESOLUTION, 3), dtype=np.uint8)
                masks[canonical] = np.False_
                continue
            image = np.asarray(data[key])
            if image.ndim != 3:
                raise ValueError(f"Camera {key} must be a single RGB image, got {image.shape}")
            if image.shape[0] == 3:
                image = np.moveaxis(image, 0, -1)
            if image.shape[-1] != 3:
                raise ValueError(f"Camera {key} must have three channels")
            if np.issubdtype(image.dtype, np.floating):
                if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                    raise ValueError(f"LeRobot floating RGB {key} must be in [0, 1]")
                image = (image * 255).astype(np.uint8)
            elif image.dtype != np.uint8:
                raise ValueError(f"Camera {key} must be uint8 or floating RGB")
            images[canonical], masks[canonical] = image, np.True_
        targets = actions - state[None] if actions is not None and self.delta_actions else actions
        if self.rl_control_key is not None and not self.for_inference:
            if state.size != self.rl_control_index or state.size + 1 > self.action_dim:
                raise ValueError("RL datasets must contain exactly rl_control_index physical joints")
            control = np.asarray(data[self.rl_control_key], dtype=np.float32)
            if control.shape == (self.action_horizon, 1):
                control = control[:, 0]
            if control.shape != (self.action_horizon,) or not np.isfinite(control).all():
                raise ValueError("RL control must contain one finite scalar per target timestep")
            control_padding = np.asarray(data[self.rl_control_key + "_is_pad"], dtype=np.bool_)
            if not np.array_equal(control_padding, padded):
                raise ValueError("RL control and joint targets must have identical temporal padding")
            if self.rl_control_threshold is not None:
                if not np.isfinite(self.rl_control_threshold):
                    raise ValueError("rl_control_threshold must be finite")
                control = (control > self.rl_control_threshold).astype(np.float32)
            elif not np.isin(control, [0.0, 1.0]).all():
                raise ValueError("RL control labels must be 0/1; configure a threshold for raw pedal values")
            # Append AFTER the physical delta: never subtract state from c.
            targets = np.concatenate([targets, control[:, None]], axis=-1)
        result = {
            "state": state,
            "force": force,
            "tactile": tactile,
            "image": images,
            "image_mask": masks,
        }
        if self.rl_control_index is not None and state.size != self.rl_control_index:
            raise ValueError("State must have rl_control_index physical coordinates")
        if not self.for_inference:
            result.update(actions=targets, action_valid_mask=~padded)
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result

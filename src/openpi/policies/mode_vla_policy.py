"""Checkpoint inference for MoDE actions, optionally followed by a learned trigger."""

import dataclasses
from pathlib import Path
import warnings

import numpy as np

from openpi.models.mode_vla import MoDEVLAConfig
from openpi.models.mode_vla_with_trigger import MoDEVLAWithTriggerConfig
from openpi.training import mode_config


@dataclasses.dataclass(frozen=True)
class DecodeMoDEActions:
    physical_dim: int
    delta_actions: bool = True

    def __call__(self, data):
        actions = np.asarray(data["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] < self.physical_dim or not np.isfinite(actions).all():
            raise ValueError("Expected a finite unnormalized action chunk")
        actions = actions[:, : self.physical_dim].copy()
        if self.delta_actions:
            state = np.asarray(data["state"], dtype=np.float32)
            if state.ndim != 1 or state.size < self.physical_dim or not np.isfinite(state[: self.physical_dim]).all():
                raise ValueError("Delta decoding requires the state of this VLA request")
            actions += state[None, : self.physical_dim]
        return {**data, "actions": actions}


@dataclasses.dataclass(frozen=True)
class DecodeMoDERLActions:
    rl_control_index: int = 63
    delta_actions: bool = False

    def __post_init__(self):
        if type(self.rl_control_index) is not int or self.rl_control_index < 1:
            raise ValueError("rl_control_index must follow the physical joints")

    def __call__(self, data):
        index = self.rl_control_index
        actions = np.asarray(data["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] <= index or not np.isfinite(actions).all():
            raise ValueError("Expected a finite H x action_dim unnormalized action chunk containing c")
        actions = actions[:, : index + 1].copy()
        if self.delta_actions:
            state = np.asarray(data["state"], dtype=np.float32)
            if state.ndim != 1 or state.size < index or not np.isfinite(state[:index]).all():
                raise ValueError("Delta decoding requires the physical state of this VLA request")
            actions[:, :index] += state[None, :index]
        raw_control = actions[:, index].copy()
        actions[:, index] = np.clip(raw_control, 0.0, 1.0)
        return {**data, "actions": actions, "rl_control": actions[:, index].copy(), "raw_rl_control": raw_control}


def create_trained_policy(
    checkpoint_dir: str | Path, *, train_config=None, num_steps: int = 10, default_prompt: str | None = None
):
    """Load config, effective statistics and weights from one complete checkpoint.

    Legacy checkpoints without metadata require an explicit original train_config.
    The caller owns observation acquisition, execution timing and robot transport.
    """
    import jax.numpy as jnp  # noqa: PLC0415

    from openpi import transforms  # noqa: PLC0415
    from openpi.models import model as model_lib  # noqa: PLC0415
    from openpi.policies.policy import Policy  # noqa: PLC0415
    from openpi.training.config import AssetsConfig  # noqa: PLC0415
    from openpi.training.config import LeRobotMoDEDataConfig  # noqa: PLC0415
    from openpi.training.config import LeRobotMoDERLDataConfig  # noqa: PLC0415

    if type(num_steps) is not int or num_steps <= 0:
        raise ValueError("num_steps must be a positive integer")
    checkpoint_dir = Path(checkpoint_dir)
    if train_config is None:
        train_config = mode_config.checkpoint_config(checkpoint_dir)
    elif (checkpoint_dir / "assets" / mode_config.MANIFEST_NAME).exists():
        mode_config.validate_checkpoint_config(train_config, checkpoint_dir)
    else:
        if train_config.model.architecture != "legacy_v1":
            raise ValueError("Manifestless checkpoints require an explicit legacy_v1 training config")
        warnings.warn(
            "Legacy checkpoint: relying on the supplied original config; metadata cannot be verified", stacklevel=2
        )
    if not isinstance(train_config.model, MoDEVLAConfig) or not isinstance(train_config.data, LeRobotMoDEDataConfig):
        raise TypeError("Use the MoDE config that trained this checkpoint")
    with_trigger = isinstance(train_config.model, MoDEVLAWithTriggerConfig)
    if with_trigger != isinstance(train_config.data, LeRobotMoDERLDataConfig):
        raise TypeError("Model and dataset trigger variants must agree")
    factory = dataclasses.replace(
        train_config.data,
        assets=AssetsConfig(assets_dir=str(checkpoint_dir / "assets"), asset_id=train_config.data.assets.asset_id),
    )
    data_config = factory.create(train_config.assets_dirs, train_config.model)
    stats = data_config.norm_stats
    if stats is None:
        raise FileNotFoundError("Inference requires the checkpoint's normalization statistics")
    physical_dim = stats["state"].mean.size
    if not 0 < physical_dim <= train_config.model.action_dim - int(with_trigger):
        raise ValueError("Checkpoint state statistics exceed the model action dimension")
    if max(sum(train_config.model.residual_indices(), ())) >= physical_dim:
        raise ValueError("Residual indices must address physical joints, not padding")
    if with_trigger and physical_dim != train_config.model.rl_control_index:
        raise ValueError("Checkpoint state statistics must match rl_control_index")
    for key, size in (
        ("state", physical_dim),
        ("actions", physical_dim + int(with_trigger)),
        ("force", train_config.model.force_dim),
        ("tactile", train_config.model.tactile_dim),
    ):
        if stats[key].mean.shape != (size,) or stats[key].std.shape != (size,):
            raise ValueError(f"Checkpoint {key} statistics must have {size} coordinates")
        if (
            not np.isfinite(stats[key].mean).all()
            or not np.isfinite(stats[key].std).all()
            or np.any(stats[key].std <= 0)
        ):
            raise ValueError(f"Checkpoint {key} statistics must be finite with positive std")
    model = train_config.model.load(
        model_lib.restore_params(checkpoint_dir / "params", dtype=jnp.dtype(train_config.model.dtype))
    )
    (adapter,) = data_config.data_transforms.inputs
    decoder = (
        DecodeMoDERLActions(physical_dim, train_config.data.delta_actions)
        if with_trigger
        else DecodeMoDEActions(physical_dim, train_config.data.delta_actions)
    )
    return Policy(
        model,
        transforms=[
            transforms.InjectDefaultPrompt(default_prompt),
            dataclasses.replace(adapter, for_inference=True, expected_state_dim=physical_dim),
            transforms.Normalize({k: stats[k] for k in ("state", "force", "tactile")}),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize({k: stats[k] for k in ("state", "actions")}),
            decoder,
        ],
        sample_kwargs={"num_steps": num_steps},
        metadata={
            "variant": "mode_vla_rl" if with_trigger else "mode_vla",
            "physical_dim": physical_dim,
            "rl_control_index": physical_dim if with_trigger else None,
            "action_horizon": train_config.model.action_horizon,
            "architecture": train_config.model.architecture,
        },
    )

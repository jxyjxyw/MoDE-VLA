"""Observation/action metadata shared by training, export and MoDE-VLA inference."""

import math

import numpy as np

FORMAT = "mode_vla.apple_rotation.student"
SOURCE_COMMIT = "47c7e9ceda599fc89f3e15f37f40d8b7b7897ede"


def validate_metadata(metadata):
    if metadata.get("format") != FORMAT or metadata.get("schema_version") != 1:
        raise ValueError("Expected version 1 apple student deployment metadata")
    if tuple(metadata.get(k) for k in ("frame_dim", "observation_frames", "history_frames", "action_dim")) != (
        67,
        3,
        30,
        22,
    ):
        raise ValueError("Expected the 67/3/30/22 student contract, not the legacy 64-feature actor")
    if metadata.get("hand_side") != "right":
        raise ValueError("This apple student was trained for the right hand")
    order = metadata.get("sdk_order", [])
    if len(order) != 22 or any(type(i) is not int for i in order) or sorted(order) != list(range(22)):
        raise ValueError("sdk_order must be a permutation of the 22 policy joint indices")
    lower, upper = (np.asarray(metadata.get(k), dtype=np.float32) for k in ("joint_lower", "joint_upper"))
    if lower.shape != (22,) or upper.shape != (22,) or not np.isfinite([lower, upper]).all() or np.any(lower >= upper):
        raise ValueError("Expected 22 finite, ordered physical joint limits")
    for key in ("action_scale", "control_dt"):
        if not isinstance(metadata.get(key), (int, float)) or not math.isfinite(metadata[key]) or metadata[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if metadata.get("force_order") != ["thumb", "index", "middle", "ring", "pinky"]:
        raise ValueError("Unexpected tactile feature order")
    if metadata.get("contact_position") != "zeros" or metadata.get("rotation_axis_frame") != "simulation_world":
        raise ValueError("Unexpected contact-position or rotation-axis contract")
    if "joint_names" in metadata:
        names = metadata["joint_names"]
        if len(names) != 22 or len(set(names)) != 22:
            raise ValueError("Expected 22 unique policy joint names")
    return metadata


def reference_metadata():
    """Explicit fallback for checkpoints trained with the source deploy.py contract.

    These limits are reference constants, not measured from a caller's USD.
    New training runs should use metadata_from_env instead.
    """
    from rl_isaaclab.scripts.deploy import LOWER  # noqa: PLC0415
    from rl_isaaclab.scripts.deploy import SDK_ORDER  # noqa: PLC0415
    from rl_isaaclab.scripts.deploy import UPPER  # noqa: PLC0415

    return validate_metadata(
        {
            "format": FORMAT,
            "schema_version": 1,
            "source_commit": SOURCE_COMMIT,
            "provenance": "reference_deploy_constants",
            "hand_side": "right",
            "frame_dim": 67,
            "observation_frames": 3,
            "history_frames": 30,
            "action_dim": 22,
            "sdk_order": list(SDK_ORDER),
            "joint_lower": (np.asarray(LOWER, dtype=np.float32) * np.float32(0.9)).tolist(),
            "joint_upper": (np.asarray(UPPER, dtype=np.float32) * np.float32(0.9)).tolist(),
            "action_scale": 1 / 24,
            "control_dt": 0.05,
            "force_order": ["thumb", "index", "middle", "ring", "pinky"],
            "contact_position": "zeros",
            "rotation_axis_frame": "simulation_world",
        }
    )


def metadata_from_env(env):
    """Record actual articulation order and scaled limits from an initialized simulator."""
    cfg = env.cfg
    if (cfg.obs_his_dim, cfg.obs_his_len, cfg.prop_hist_len, cfg.action_space) != (67, 3, 30, 22):
        raise ValueError("Expected the source 67/3/30/22 environment")
    if env.actuated_dof_indices != list(range(22)):
        raise ValueError("Expected all 22 joints in policy order")
    lower, upper = (x.detach().cpu().numpy() for x in (env.hand_dof_lower_limits, env.hand_dof_upper_limits))
    if not np.all(lower == lower[0]) or not np.all(upper == upper[0]):
        raise ValueError("All environments must share deployment joint limits")
    names = list(env.hand.joint_names)
    # The source config lists joints in the SDK's anatomical order; the environment
    # sorts actuator indices into the articulation's policy order.
    sdk_order = [names.index(name) for name in cfg.actuated_joint_names]
    return validate_metadata(
        {
            "format": FORMAT,
            "schema_version": 1,
            "source_commit": SOURCE_COMMIT,
            "provenance": "training_environment",
            "hand_side": "right",
            "frame_dim": 67,
            "observation_frames": 3,
            "history_frames": 30,
            "action_dim": 22,
            "joint_names": names,
            "sdk_order": sdk_order,
            "joint_lower": lower[0].tolist(),
            "joint_upper": upper[0].tolist(),
            "action_scale": float(cfg.action_scale),
            "control_dt": float(env.step_dt),
            "force_order": ["thumb", "index", "middle", "ring", "pinky"],
            "contact_position": "zeros",
            "rotation_axis_frame": "simulation_world",
            "training_rotation_axes": [list(axis) for axis in cfg.rot_axis],
            "training_hand_quaternion_wxyz": list(cfg.hand_init_pose[1]),
        }
    )

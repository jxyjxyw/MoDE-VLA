"""Run the 67-feature ProprioAdapt student on one right Sharpa Wave hand."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from rl_isaaclab.algo.models.models import ActorCritic
from rl_isaaclab.algo.models.running_mean_std import RunningMeanStd
from rl_isaaclab.scripts.wave_hardware import connect_right_hand


PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PACKAGE / "tasks/inhand_rotate/agents/ppo_cfg.yaml"
GRASP = PACKAGE / "cache/deploy_init_traj.npy"
AXES = [(0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0)]

# Index an Isaac Lab joint vector with SDK_ORDER to issue an SDK command in radians.
SDK_ORDER = [4, 9, 14, 19, 21, 0, 5, 10, 15, 1, 6, 11, 16, 3, 8, 13, 18, 2, 7, 12, 17, 20]
POLICY_ORDER = np.argsort(SDK_ORDER).tolist()
LOWER = [
    -0.1745,
    -0.1745,
    0,
    -0.1745,
    -0.1745,
    -0.3491,
    -0.3491,
    -0.1745,
    -0.3491,
    -0.3491,
    0,
    0,
    -0.3491,
    0,
    -0.5236,
    0,
    0,
    0,
    0,
    -0.3491,
    0,
    0,
]
UPPER = [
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
]


class StudentController:
    def __init__(self, checkpoint, config, device):
        self.device = device
        self.lower = torch.tensor(LOWER, device=device) * 0.9
        self.upper = torch.tensor(UPPER, device=device) * 0.9
        self.history = torch.zeros((1, 30, 67), device=device)
        self.target = torch.zeros(22, device=device)

        self.model = ActorCritic(
            {
                "actor_units": config["network"]["mlp"]["units"],
                "priv_mlp_units": config["network"]["priv_mlp"]["units"],
                "actions_num": 22,
                "input_shape": (201,),
                "hist_dim": 67,
                "priv_info": True,
                "proprio_adapt": True,
                "priv_info_dim": config["algorithm"]["priv_info_dim"],
            }
        )
        self.obs_norm = RunningMeanStd((201,))
        self.history_norm = RunningMeanStd((30, 67))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "sa_mean_std" not in state:
            raise ValueError("Expected a stage2_nn student checkpoint with sa_mean_std")
        for module, key in (
            (self.model, "model"),
            (self.obs_norm, "running_mean_std"),
            (self.history_norm, "sa_mean_std"),
        ):
            module.load_state_dict(state[key], strict=True)
            module.to(device).eval()

    def joint_positions(self, angles):
        values = torch.as_tensor(angles, dtype=torch.float32, device=self.device)
        if values.shape != (22,) or not values.isfinite().all():
            raise ValueError("Expected 22 finite SDK joint angles in radians")
        return values[POLICY_ORDER]

    def observe(self, sdk_angles, force, axis, *, reset=False):
        positions = self.joint_positions(sdk_angles)
        scaled = (2 * positions - self.upper - self.lower) / (self.upper - self.lower)
        frame = torch.cat(
            (
                scaled,
                positions if reset else self.target,
                scaled.new_tensor(force),
                scaled.new_zeros(15),
                scaled.new_tensor(axis),
            )
        )
        if reset:
            self.history[:] = frame
        else:
            self.history = self.history.roll(-1, dims=1)
            self.history[0, -1] = frame

    def next_command(self):
        action = self.model.act_inference(
            {
                "obs": self.obs_norm(self.history[:, -3:].reshape(1, 201)),
                "proprio_hist": self.history_norm(self.history),
            }
        )[0]
        if not action.isfinite().all():
            raise ValueError("Student produced a non-finite action")
        self.target = (self.target + action.clamp(-1, 1) / 24).clamp(self.lower, self.upper)
        return self.target[SDK_ORDER].cpu().tolist()


def run_hand(controller, trajectory, hardware):
    # Verify joint feedback and all five tactile channels before the first motion.
    controller.joint_positions(hardware.angles())
    hardware.forces()
    hardware.command([0.0] * 22)
    time.sleep(3)
    hardware.set_speed(0.5)
    for index, pose in enumerate(trajectory[:-2]):
        hardware.command(pose.tolist())
        time.sleep(0.03)
        if max(hardware.forces()) >= 1.0:
            break
    else:
        raise RuntimeError("Grasp trajectory ended without reaching the contact threshold")

    # The reference deployment seeds incremental control two grasp samples ahead.
    controller.target = controller.joint_positions(trajectory[index + 2])
    controller.observe(hardware.angles(), hardware.forces(), AXES[0], reset=True)
    print(f"Contact at grasp sample {index}. Running policy. Press Ctrl-C to stop.", flush=True)
    step = 0
    while True:
        hardware.command(controller.next_command())
        time.sleep(1 / 20)
        controller.observe(hardware.angles(), hardware.forces(), AXES[(step // 300) % len(AXES)])
        step += 1


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="stage2_nn student .pth")
    parser.add_argument("--device", default="cpu", help="PyTorch inference device (default: cpu)")
    parser.add_argument("--serial", help="Right hand serial number if multiple right hands are visible")
    parser.add_argument(
        "--tactile", choices=("onboard", "host"), default="onboard", help="SDK tactile source (default: onboard)"
    )
    parser.add_argument("--dry-run", action="store_true", help="Check policy and joint commands offline")
    args = parser.parse_args()
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    config_path = args.checkpoint.parent.parent / "agent.yaml"
    if not config_path.is_file():
        config_path = DEFAULT_CONFIG
    print(f"Using network config {config_path}")
    with config_path.open() as file:
        controller = StudentController(args.checkpoint, yaml.safe_load(file), args.device)
    trajectory = np.load(GRASP, allow_pickle=False)
    if trajectory.ndim != 2 or trajectory.shape[1] != 22 or len(trajectory) < 3 or not np.isfinite(trajectory).all():
        raise ValueError(f"Invalid grasp trajectory at {GRASP}")
    # Exercise normalization, inference and command conversion before connecting to the SDK.
    controller.target = controller.joint_positions(trajectory[2])
    controller.observe(trajectory[0], np.zeros(5), AXES[0], reset=True)
    command = controller.next_command()
    if args.dry_run:
        print(f"Offline check passed: (1, 201) + (1, 30, 67) -> {len(command)} finite joint targets")
        return
    with connect_right_hand(args.serial, args.tactile) as hardware:
        run_hand(controller, trajectory, hardware)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
import argparse
import json
import sys
from datetime import datetime
from math import gcd, isfinite
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train the SharpaWave apple rotation policy.")
parser.add_argument("--task", default="Isaac-Inhand-Rotate-Sharpa-Wave-v0")
parser.add_argument("--num_envs", type=int)
parser.add_argument("--seed", type=int)
parser.add_argument("--cache", help="Grasp cache file prefix")
parser.add_argument("--load_path", type=Path)
parser.add_argument("--max_agent_steps", type=int, help="Aggregate environment transitions, rounded up to a batch")
parser.add_argument("--algorithm", choices=["PPO", "ProprioAdapt"])
parser.add_argument(
    "--student-gravity-z",
    type=float,
    help="Required for ProprioAdapt: fixed negative Z gravity in m/s^2 (for example -9.81)",
)
parser.add_argument("--resume", action="store_true", help="Initialize PPO from saved weights")
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()
sys.argv = [sys.argv[0], *overrides]
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils.hydra import hydra_task_config

import rl_isaaclab.tasks.inhand_rotate
from rl_isaaclab.algo.padapt.padapt import ProprioAdapt
from rl_isaaclab.algo.ppo.ppo import PPO
from rl_isaaclab.contracts import metadata_from_env
from rl_isaaclab.wrapper.sharpa_wave_env_wrapper import GymStyleEnvWrapper

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args.task, "agent_cfg_entry_point")
def main(env_cfg, agent_cfg):
    settings = agent_cfg["algorithm"]
    algo = args.algorithm or agent_cfg["algo"]
    adapt = algo == "ProprioAdapt"
    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    count = env_cfg.scene.num_envs
    if count <= 0 or count % env_cfg.scale_range[2]:
        raise ValueError(f"num_envs must be a positive multiple of {env_cfg.scale_range[2]}")
    settings["num_actors"] = count
    batch = count * settings["horizon_length"]
    # Preserve the configured size when possible, and evenly partition small runs.
    settings["minibatch_size"] = gcd(batch, min(settings["minibatch_size"], batch))
    limit_key = "max_adapt_steps" if adapt else "max_agent_steps"
    if args.max_agent_steps is not None:
        settings[limit_key] = args.max_agent_steps
    if settings[limit_key] <= 0:
        raise ValueError("Training requires a positive step limit")
    agent_cfg["algo"] = algo
    env_cfg.seed = agent_cfg["seed"] = args.seed if args.seed is not None else agent_cfg["seed"]
    env_cfg.sim.device = agent_cfg["device"] = args.device or env_cfg.sim.device
    if args.cache:
        env_cfg.grasp_cache_path = args.cache
    if adapt:
        if args.student_gravity_z is None:
            raise ValueError(
                "ProprioAdapt requires --student-gravity-z; choose the intended deployment gravity "
                "(for example -9.81), or explicitly use -0.05 for an installation smoke test"
            )
        if not isfinite(args.student_gravity_z) or args.student_gravity_z >= 0:
            raise ValueError("--student-gravity-z must be finite and negative")
        env_cfg.sim.gravity = (0.0, 0.0, args.student_gravity_z)
        env_cfg.gravity_curriculum = False
        print(f"Student fixed gravity: {env_cfg.sim.gravity} m/s^2; gravity curriculum disabled")
    elif args.student_gravity_z is not None:
        raise ValueError("--student-gravity-z applies only to ProprioAdapt")
    if args.load_path:
        agent_cfg["load_path"] = str(args.load_path)
    if adapt or args.resume:
        if not Path(agent_cfg["load_path"] or "").is_file():
            raise FileNotFoundError("Training from saved weights requires a valid --load_path")

    run = Path("logs") / settings["experiment_name"] / datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    run.mkdir(parents=True)
    print(f"Training source: {rl_isaaclab.tasks.inhand_rotate.__file__}")
    print(f"Training run: {run.resolve()}")
    dump_yaml(str(run / "agent.yaml"), agent_cfg)
    dump_yaml(str(run / "env.yaml"), env_cfg)
    env = gym.make(args.task, cfg=env_cfg)
    try:
        # Record actual USD order/limits for checkpoint deployment. Training math is unchanged.
        (run / "deployment.json").write_text(json.dumps(metadata_from_env(env.unwrapped), indent=2) + "\n")
        wrapped = GymStyleEnvWrapper(env, clip_actions=env_cfg.clip_actions)
        cls = {"PPO": PPO, "ProprioAdapt": ProprioAdapt}[algo]
        trainer = cls(wrapped, output_dir=str(run), config=agent_cfg)
        if adapt or args.resume:
            print(f"Loading checkpoint: {agent_cfg['load_path']}")
            trainer.restore_train(agent_cfg["load_path"])
        trainer.train()
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()

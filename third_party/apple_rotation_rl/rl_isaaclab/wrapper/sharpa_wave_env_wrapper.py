# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
import gymnasium as gym
import torch


class GymStyleEnvWrapper:
    """Expose the batched policy space, reset and step interface used by both trainers."""

    def __init__(self, env, clip_actions):
        self.env = env
        self.clip_actions = clip_actions
        base = env.unwrapped
        self.cfg = base.cfg
        self.prop_hist_len = self.cfg.prop_hist_len
        self.observation_space = gym.vector.utils.batch_space(base.single_observation_space["policy"], base.num_envs)
        self.action_space = env.action_space
        if clip_actions is not None:
            single_action = gym.spaces.Box(-clip_actions, clip_actions, shape=base.single_action_space.shape)
            self.action_space = gym.vector.utils.batch_space(single_action, base.num_envs)
        # Keep the source wrapper's initial simulation reset.
        self.env.reset()

    def reset(self):
        obs, _ = self.env.reset()
        obs["obs"] = obs["policy"]
        return obs

    def step(self, actions):
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        obs, reward, terminated, truncated, extras = self.env.step(actions)
        obs["obs"] = obs["policy"]
        if not self.cfg.is_finite_horizon:
            extras["time_outs"] = truncated
        return obs, reward, (terminated | truncated).long(), extras

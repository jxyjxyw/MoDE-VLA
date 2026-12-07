# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import numpy as np
import torch
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import carb
import isaaclab.sim as sim_utils
import omni.physics.tensors.impl.api as physx
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_conjugate, quat_mul, axis_angle_from_quat, saturate


if TYPE_CHECKING:
    from .sharpa_wave_env_cfg import SharpaWaveEnvCfg


class SharpaWaveInhandRotateEnv(DirectRLEnv):
    cfg: SharpaWaveEnvCfg

    def __init__(self, cfg: SharpaWaveEnvCfg, render_mode: str | None = None, **kwargs):
        hand_usd = Path(cfg.robot_cfg.spawn.usd_path).expanduser()
        if not hand_usd.is_file():
            raise FileNotFoundError(
                f"Right-hand USD not found at {hand_usd}. "
                "Set SHARPA_HAND_USD to the external right_sharpa_wave.usda (see README.md)."
            )
        cfg.robot_cfg.spawn.usd_path = str(hand_usd.resolve())
        self.reset_height_lower = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device)
        self.reset_height_upper = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device)

        super().__init__(cfg, render_mode, **kwargs)

        self.num_hand_dofs = self.hand.num_joints

        # buffers for position targets
        self.prev_targets = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)
        self.cur_targets = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)

        # buffers for object
        self.object_pos = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.object_rot = torch.zeros((self.num_envs, 4), dtype=torch.float, device=self.device)
        self.object_pos_prev = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.object_rot_prev = torch.zeros((self.num_envs, 4), dtype=torch.float, device=self.device)
        self.object_default_pose = torch.zeros((self.num_envs, 7), dtype=torch.float, device=self.device)
        self.rb_forces = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)

        # buffers for data
        self.obs_buf_lag_history = torch.zeros(
            (self.num_envs, 80, self.cfg.obs_his_dim), device=self.device, dtype=torch.float
        )
        self.at_reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.proprio_hist_buf = torch.zeros(
            (self.num_envs, self.cfg.prop_hist_len, self.cfg.obs_his_dim), device=self.device, dtype=torch.float
        )
        self.priv_info_buf = torch.zeros((self.num_envs, self.cfg.priv_info_dim), device=self.device, dtype=torch.float)

        # list of actuated joints
        self.actuated_dof_indices = list()
        for joint_name in cfg.actuated_joint_names:
            self.actuated_dof_indices.append(self.hand.joint_names.index(joint_name))
        self.actuated_dof_indices.sort()

        # joint limits
        joint_pos_limits = self.hand.root_physx_view.get_dof_limits().to(self.device)
        self.hand_dof_lower_limits = joint_pos_limits[..., 0] * self.cfg.dof_limits_scale
        self.hand_dof_upper_limits = joint_pos_limits[..., 1] * self.cfg.dof_limits_scale

        self.p_gain_default = self.hand.data.default_joint_stiffness[:, self.actuated_dof_indices].clone()
        self.d_gain_default = self.hand.data.default_joint_damping[:, self.actuated_dof_indices].clone()

        self.p_gain = self.p_gain_default.clone()
        self.d_gain = self.d_gain_default.clone()

        if self.cfg.torque_control:
            self.hand.data.default_joint_stiffness = torch.zeros_like(self.p_gain_default, device=self.device)
            self.hand.data.default_joint_damping = torch.zeros_like(self.d_gain_default, device=self.device)

            for key, act in self.hand.actuators.items():
                act.stiffness = torch.zeros_like(act.stiffness, device=self.device)
                act.damping = torch.zeros_like(act.damping, device=self.device)

        # grasp_cache
        if self.num_envs % self.cfg.scale_range[2] != 0:
            raise ValueError(f"num_envs must be divisible by {self.cfg.scale_range[2]}")
        if self.cfg.grasp_cache_path:
            self.saved_grasping_states = (
                torch.from_numpy(
                    np.load(
                        f"{self.cfg.grasp_cache_path}_{self.cfg.scale_range[0]}-{self.cfg.scale_range[1]}-{self.cfg.scale_range[2]}_usd_{len(self.cfg.object_usd_paths)}.npy"
                    )
                )
                .float()
                .to(self.device)
            )

            self.bucket_grasp = self.saved_grasping_states.shape[2]
            self.bucket_env = int(self.num_envs / self.cfg.scale_range[2])
        else:
            self.saved_grasping_states = None

        self.rot_axis_choice = torch.tensor(self.cfg.rot_axis, dtype=torch.float32).to(self.device)
        self.rot_axis = self.rot_axis_choice[0].repeat(self.num_envs, 1)

        # contact buffers
        self._contact_body_ids = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
        self._contact_body_ids_disable = torch.tensor(self.cfg.disable_tactile_ids, dtype=torch.long)
        self.last_contacts = torch.zeros(
            (self.num_envs, len(self._contact_body_ids)), dtype=torch.float, device=self.device
        )
        # randomize
        if self.cfg.randomize_friction:
            rand_friction = torch.empty(self.num_envs).uniform_(
                self.cfg.randomize_friction_scale_lower, self.cfg.randomize_friction_scale_upper
            )
            rand_friction = rand_friction.reshape(self.num_envs, 1)
            rand_friction_object = rand_friction.clone() * self.cfg.object_base_friction
            self.set_friction(self.object, rand_friction_object, self.num_envs)
            # IMPORTANT, ELASTOMER MATERIAL IDS
            material_elastomer_ids = [19, 20, 22, 23, 25]
            rand_friction_hand = (
                rand_friction.clone().repeat(1, 26) * self.cfg.metal_base_friction
            )  # One coefficient per body in the pinned 26-body hand asset.
            rand_friction_hand[:, material_elastomer_ids] = (
                rand_friction_hand[:, material_elastomer_ids]
                / self.cfg.metal_base_friction
                * self.cfg.elastomer_base_friction
            )
            self.set_friction(self.hand, rand_friction_hand, self.num_envs)
            self.priv_info_buf[:, 3] = rand_friction.squeeze()
        if self.cfg.randomize_com:
            rand_com = torch.empty([self.num_envs, 3]).uniform_(
                self.cfg.randomize_com_lower, self.cfg.randomize_com_upper
            )
            self.set_com(self.object, rand_com, self.num_envs)
            self.priv_info_buf[:, 5:8] = self.object.root_physx_view.get_coms().reshape(self.num_envs, -1)[:, :3]
        if self.cfg.randomize_mass:
            rand_mass = torch.empty(self.num_envs).uniform_(
                self.cfg.randomize_mass_lower, self.cfg.randomize_mass_upper
            )
            self.set_mass(self.object, rand_mass, self.num_envs)
            self.priv_info_buf[:, 4] = self.object.root_physx_view.get_masses().reshape(self.num_envs)

        # physics_sim_view
        self.physics_sim_view: physx.SimulationView = sim_utils.SimulationContext.instance().physics_sim_view

    def _setup_scene(self):
        # add hand, in-hand object, and goal object
        self.hand = Articulation(self.cfg.robot_cfg)
        self.object = RigidObject(self.cfg.object_cfg)
        # add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        # clone and replicate (no need to filter for this environment)

        self.scene.filter_collisions()
        # add articulation to scene - we must register to scene to randomize with EventManager
        self.scene.articulations["robot"] = self.hand
        self.scene.rigid_objects["object"] = self.object
        # contact sensors
        self._contact_sensor = []
        for id in range(len(self.cfg.contact_sensor)):
            self._contact_sensor.append(ContactSensor(self.cfg.contact_sensor[id]))
            self.scene.sensors[f"contact_sensor_{id}"] = self._contact_sensor[id]
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        actions = saturate(actions, torch.tensor(-self.cfg.clip_actions), torch.tensor(self.cfg.clip_actions))
        self.actions = actions.clone()
        targets = self.prev_targets + self.cfg.action_scale * self.actions
        self.cur_targets[:, self.actuated_dof_indices] = saturate(
            targets,
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )
        self.object_pos_prev[:] = self.object_pos
        self.object_rot_prev[:] = self.object_rot

        if self.cfg.force_scale > 0.0:
            self.rb_forces *= torch.pow(
                torch.tensor(self.cfg.force_decay, dtype=torch.float32), self.physics_dt / self.cfg.force_decay_interval
            )
            # apply new forces
            obj_mass = self.object.root_physx_view.get_masses().reshape(self.num_envs).to(self.device)
            prob = self.cfg.random_force_prob_scalar
            force_indices = (torch.less(torch.rand(self.num_envs, device=self.device), prob)).nonzero().to(self.device)
            self.rb_forces[force_indices, :] = (
                torch.randn(self.rb_forces[force_indices, :].shape, device=self.device)
                * obj_mass[force_indices, None]
                * self.cfg.force_scale
            )
            self.object.set_external_force_and_torque(
                forces=self.rb_forces.reshape(self.num_envs, 1, 3), torques=torch.zeros(self.num_envs, 1, 3)
            )

    def _apply_action(self) -> None:
        self._refresh_lab()
        if self.cfg.torque_control:
            cur_targets = self.cur_targets.clone()
            noise = (torch.rand(self.hand_dof_pos.shape, device=self.device) * 2.0 - 1.0) * self.cfg.target_noise_scale
            cur_targets[:, self.actuated_dof_indices] += noise
            self.torques = self.p_gain * (cur_targets - self.hand_dof_pos) - self.d_gain * self.hand_dof_vel
            self.hand.set_joint_effort_target(
                self.torques[:, self.actuated_dof_indices], joint_ids=self.actuated_dof_indices
            )
        else:
            self.hand.set_joint_position_target(
                self.cur_targets[:, self.actuated_dof_indices], joint_ids=self.actuated_dof_indices
            )
        self.prev_targets[:, self.actuated_dof_indices] = self.cur_targets[:, self.actuated_dof_indices]

    def _get_observations(self) -> dict:
        self._refresh_lab()
        obs = self.compute_observations()
        observations = {
            "policy": obs,
            "priv_info": self.priv_info_buf,
            "proprio_hist": self.proprio_hist_buf,
        }
        return observations

    def _get_rewards(self) -> torch.Tensor:
        object_angvel = (
            axis_angle_from_quat(quat_mul(self.object_rot, quat_conjugate(self.object_rot_prev))) / self.step_dt
        )
        rotate_reward = saturate(
            (object_angvel * self.rot_axis).sum(-1),
            torch.tensor(self.cfg.angvel_clip_min),
            torch.tensor(self.cfg.angvel_clip_max),
        )
        object_linvel_penalty = torch.norm(self.object_pos - self.object_pos_prev, p=1, dim=-1) / self.step_dt
        pos_diff_penalty = (
            (
                self.hand_dof_pos[:, self.actuated_dof_indices]
                - self.hand.data.default_joint_pos[:, self.actuated_dof_indices]
            )
            ** 2
        ).sum(-1)
        torque_penalty = (self.hand_dof_torque[:, self.actuated_dof_indices] ** 2).sum(-1)
        work_penalty = (
            (self.hand_dof_torque[:, self.actuated_dof_indices] * self.hand_dof_vel[:, self.actuated_dof_indices]).sum(
                -1
            )
        ) ** 2
        object_pos_diff = 1.0 / (torch.norm(self.object_pos - self.object_default_pose.clone()[:, :3], dim=-1) + 0.001)

        total_reward = compute_rewards(
            rotate_reward,
            self.cfg.rotate_reward_scale,
            object_linvel_penalty,
            self.cfg.object_linvel_penalty_scale,
            pos_diff_penalty,
            self.cfg.pos_diff_penalty_scale,
            torque_penalty,
            self.cfg.torque_penalty_scale,
            work_penalty,
            self.cfg.work_penalty_scale,
            object_pos_diff,
            self.cfg.object_pos_reward_scale,
        )

        self.extras["rotate_reward"] = rotate_reward.mean()
        self.extras["object_linvel_penalty"] = object_linvel_penalty.mean()
        self.extras["pos_diff_penalty"] = pos_diff_penalty.mean()
        self.extras["torque_penalty"] = torque_penalty.mean()
        self.extras["work_penalty"] = work_penalty.mean()
        self.extras["object_pos_diff"] = object_pos_diff.mean()
        self.extras["roll"] = object_angvel[:, 0].mean()
        self.extras["pitch"] = object_angvel[:, 1].mean()
        self.extras["yaw"] = object_angvel[:, 2].mean()
        self.extras["gravity_x"] = self.physics_sim_view.get_gravity()[0]
        self.extras["gravity_y"] = self.physics_sim_view.get_gravity()[1]
        self.extras["gravity_z"] = self.physics_sim_view.get_gravity()[2]
        self.extras["total_reward"] = total_reward.mean()
        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._refresh_lab()
        height_reset_upper = self.object_pos[:, 2] > self.reset_height_upper
        height_reset_lower = self.object_pos[:, 2] < self.reset_height_lower
        height_reset = height_reset_upper | height_reset_lower
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        self.extras["height_reset_upper"] = height_reset_upper.float().mean()
        self.extras["height_reset_lower"] = height_reset_lower.float().mean()
        self.extras["time_out"] = time_out.float().mean()
        if (
            self.extras["height_reset_upper"] < 5e-4
            and self.extras["height_reset_lower"] < 5e-4
            and self.cfg.gravity_curriculum
            and self.common_step_counter > 1000
        ):
            gravity_amp = self.physics_sim_view.get_gravity()
            gravity_amp = torch.sqrt(torch.tensor(gravity_amp[0] ** 2 + gravity_amp[1] ** 2 + gravity_amp[2] ** 2))
            if gravity_amp < 10:  # max gravity set to 10
                new_gravity = carb.Float3(0.0, 0.0, -gravity_amp - 0.05)
                self.physics_sim_view.set_gravity(new_gravity)
                print(f"update gravity: {new_gravity}")
        return height_reset, time_out

    def _rand_pd_scales(self, lower, upper, num_envs, n_dofs):
        rand_scale_s = torch.distributions.Uniform(lower, 1).sample((num_envs, n_dofs)).to(self.device)
        rand_scale_l = torch.distributions.Uniform(1, upper).sample((num_envs, n_dofs)).to(self.device)
        mask_choice = torch.rand((num_envs, n_dofs), device=self.device) > 0.5
        rand_scale = torch.where(mask_choice, rand_scale_s, rand_scale_l)
        return rand_scale

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES
        # resets articulation and rigid body attributes
        super()._reset_idx(env_ids)

        # rot axis
        self.rot_axis[env_ids] = self.rot_axis_choice[
            torch.randint(len(self.rot_axis_choice), (len(env_ids),), device=self.device)
        ]

        # pd randomize
        if self.cfg.randomize_pd_gains:
            assert self.cfg.randomize_p_gain_scale_lower <= 1, (
                "pd scale lower bound must be <= 1, upper bound must be >= 1"
            )
            assert self.cfg.randomize_p_gain_scale_upper >= 1, (
                "pd scale lower bound must be <= 1, upper bound must be >= 1"
            )
            assert self.cfg.randomize_d_gain_scale_lower <= 1, (
                "pd scale lower bound must be <= 1, upper bound must be >= 1"
            )
            assert self.cfg.randomize_d_gain_scale_upper >= 1, (
                "pd scale lower bound must be <= 1, upper bound must be >= 1"
            )
            rand_scale = self._rand_pd_scales(
                self.cfg.randomize_p_gain_scale_lower,
                self.cfg.randomize_p_gain_scale_upper,
                len(env_ids),
                self.num_hand_dofs,
            )
            self.p_gain[env_ids] = self.p_gain_default[env_ids] * rand_scale
            rand_scale = self._rand_pd_scales(
                self.cfg.randomize_d_gain_scale_lower,
                self.cfg.randomize_d_gain_scale_upper,
                len(env_ids),
                self.num_hand_dofs,
            )
            self.d_gain[env_ids] = self.d_gain_default[env_ids] * rand_scale

        # pose cache
        if self.saved_grasping_states is not None:
            sampled_pose_idx = torch.randint(0, self.bucket_grasp, size=(self.bucket_env,))
            saved_grasping_states_picked = torch.zeros((self.num_envs, 29), device=self.device)
            for scale_id in range(self.cfg.scale_range[2]):
                usd_ids = torch.arange(
                    scale_id * self.bucket_env, (scale_id + 1) * self.bucket_env, device=self.device
                ) % len(self.cfg.object_usd_paths)
                saved_grasping_states_picked[scale_id * self.bucket_env : (scale_id + 1) * self.bucket_env] = (
                    self.saved_grasping_states[scale_id, usd_ids, sampled_pose_idx]
                )
            sampled_pose = saved_grasping_states_picked[env_ids].clone()
        else:
            raise RuntimeError("No saved grasping states found")

        if self.cfg.reset_random_quat:
            rotate_center = self.hand.data.default_root_state.clone()[env_ids, :3]
            q_rand = get_random_rotation(env_ids, self.device)
            self.rot_axis[env_ids] = rotate_axis_by_quat(self.rot_axis[env_ids], q_rand)

        # reset object
        object_default_state = self.object.data.default_root_state.clone()[env_ids]
        # global object positions
        if self.cfg.reset_random_quat:
            _, object_default_pos = apply_random_rotation_with_center(
                object_default_state[:, 3:7], object_default_state[:, 0:3], rotate_center, q_rand
            )
            self.object_default_pose[env_ids, :3] = object_default_pos.clone()
            object_default_state[:, 3:7], object_default_state[:, 0:3] = apply_random_rotation_with_center(
                sampled_pose[:, 25:29], sampled_pose[:, 22:25], rotate_center, q_rand
            )
            object_default_state[:, 0:3] += self.scene.env_origins[env_ids]
        else:
            self.object_default_pose[env_ids, :3] = object_default_state[:, :3].clone()
            object_default_state[:, 0:3] = sampled_pose[:, 22:25] + self.scene.env_origins[env_ids]
            object_default_state[:, 3:7] = sampled_pose[:, 25:29]
        object_default_state[:, 7:] = torch.zeros_like(self.object.data.default_root_state[env_ids, 7:])
        self.object.write_root_pose_to_sim(object_default_state[:, :7], env_ids)
        self.object.write_root_velocity_to_sim(object_default_state[:, 7:], env_ids)
        self.object_default_pose[env_ids, 3:7] = object_default_state[:, 3:7]
        self.rb_forces[env_ids, :] = 0.0

        self.reset_height_lower[env_ids] = (
            object_default_state[:, 2] - (self.cfg.reset_height_upper - self.cfg.reset_height_lower) / 2
        )
        self.reset_height_upper[env_ids] = (
            object_default_state[:, 2] + (self.cfg.reset_height_upper - self.cfg.reset_height_lower) / 2
        )

        # reset hand
        hand_default_state = self.hand.data.default_root_state.clone()[env_ids]
        if self.cfg.reset_random_quat:
            hand_default_state[:, 3:7], hand_default_state[:, 0:3] = apply_random_rotation_with_center(
                hand_default_state[:, 3:7], hand_default_state[:, :3], rotate_center, q_rand
            )
        hand_default_state[:, 0:3] += self.scene.env_origins[env_ids]
        self.hand.write_root_state_to_sim(hand_default_state, env_ids)
        dof_pos = sampled_pose[:, :22]
        dof_vel = torch.zeros_like(self.hand.data.default_joint_vel[env_ids])
        self.prev_targets[env_ids] = dof_pos
        self.cur_targets[env_ids] = dof_pos
        self.hand.set_joint_position_target(dof_pos, env_ids=env_ids)
        self.hand.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)
        self._refresh_lab()
        self.object_pos_prev[env_ids] = self.object_pos[env_ids]
        self.object_rot_prev[env_ids] = self.object_rot[env_ids]

        # reset data buffers
        self.last_contacts[env_ids] = 0
        self.proprio_hist_buf[env_ids] = 0
        self.at_reset_buf[env_ids] = 1

    def _refresh_lab(self):
        # data for hand
        self.hand_dof_pos = self.hand.data.joint_pos
        self.hand_dof_vel = self.hand.data.joint_vel
        self.hand_dof_torque = self.hand.data.applied_torque

        # data for object
        self.object_pos = self.object.data.root_pos_w - self.scene.env_origins
        self.object_rot = self.object.data.root_quat_w
        self.object_linvel = self.object.data.root_lin_vel_w
        self.object_angvel = self.object.data.root_ang_vel_w

    def compute_observations(self):
        # contact
        net_contact_forces_history = torch.cat(
            [
                self._contact_sensor[id].data.net_forces_w_history[:, :, 0, :].unsqueeze(2)
                for id in self._contact_body_ids
            ],
            dim=2,
        )
        norm_contact_forces_history = torch.norm(net_contact_forces_history, dim=-1)
        smooth_contact_forces = norm_contact_forces_history[
            :, 0, :
        ] * self.cfg.contact_smooth + norm_contact_forces_history[:, 1, :] * (1 - self.cfg.contact_smooth)
        smooth_contact_forces[:, self._contact_body_ids_disable] = 0.0
        if self.cfg.binary_contact:
            binary_contacts = torch.where(smooth_contact_forces > self.cfg.contact_threshold, 1.0, 0.0)
            latency_samples = torch.rand_like(self.last_contacts)
            latency = torch.where(latency_samples < self.cfg.contact_latency, 1.0, 0.0)
            self.last_contacts = self.last_contacts * latency + binary_contacts * (1 - latency)
            mask = torch.rand_like(self.last_contacts)
            mask = torch.where(mask < self.cfg.contact_sensor_noise, 0.0, 1.0)
            sensed_contacts = torch.where(self.last_contacts > 0.1, mask * self.last_contacts, self.last_contacts)
        else:
            latency_samples = torch.rand_like(self.last_contacts)
            latency = torch.where(latency_samples < self.cfg.contact_latency, 1.0, 0.0)
            self.last_contacts = self.last_contacts * latency + smooth_contact_forces * (1 - latency)
            sensed_contacts = self.last_contacts.clone()

        contact_pos = torch.zeros(self.num_envs, 15, device=self.device)

        if not self.cfg.enable_tactile:
            sensed_contacts[:] = 0.0

        # deal with normal observation, do sliding window
        prev_obs_buf = self.obs_buf_lag_history[:, 1:].clone()
        joint_noise_matrix = (
            torch.rand(self.hand_dof_pos.shape, device=self.device) * 2.0 - 1.0
        ) * self.cfg.joint_noise_scale
        cur_obs_buf = (
            unscale(joint_noise_matrix + self.hand_dof_pos, self.hand_dof_lower_limits, self.hand_dof_upper_limits)
            .clone()
            .unsqueeze(1)
        )
        cur_tar_buf = self.cur_targets[:, None]
        cur_obs_buf = torch.cat([cur_obs_buf, cur_tar_buf], dim=-1)
        cur_obs_buf = torch.cat(
            [cur_obs_buf, sensed_contacts.clone().unsqueeze(1), contact_pos.clone().unsqueeze(1)], dim=-1
        )
        cur_obs_buf = torch.cat([cur_obs_buf, self.rot_axis.clone().unsqueeze(1)], dim=-1)

        self.obs_buf_lag_history[:] = torch.cat([prev_obs_buf, cur_obs_buf], dim=1)

        # refill the initialized buffers
        at_reset_env_ids = self.at_reset_buf.nonzero(as_tuple=False).squeeze(-1)
        self.obs_buf_lag_history[at_reset_env_ids, :, 0:22] = (
            unscale(
                self.hand_dof_pos[at_reset_env_ids],
                self.hand_dof_lower_limits[at_reset_env_ids],
                self.hand_dof_upper_limits[at_reset_env_ids],
            )
            .clone()
            .unsqueeze(1)
        )
        self.obs_buf_lag_history[at_reset_env_ids, :, 22:44] = self.hand_dof_pos[at_reset_env_ids].unsqueeze(1)
        self.obs_buf_lag_history[at_reset_env_ids, :, 44:49] = sensed_contacts[at_reset_env_ids].unsqueeze(1)
        self.obs_buf_lag_history[at_reset_env_ids, :, 49:64] = contact_pos[at_reset_env_ids].unsqueeze(1)
        self.obs_buf_lag_history[at_reset_env_ids, :, 64:67] = self.rot_axis[at_reset_env_ids].unsqueeze(1)

        self.at_reset_buf[at_reset_env_ids] = 0
        obs_buf = (self.obs_buf_lag_history[:, -3:].reshape(self.num_envs, -1)).clone()

        self.proprio_hist_buf[:] = self.obs_buf_lag_history[:, -self.cfg.prop_hist_len :].clone()
        self.priv_info_buf[:, 0:3] = self.object_pos - self.object_default_pose[:, :3]
        self.priv_info_buf[:, 8:12] = self.object_rot
        self.priv_info_buf[:, 12:15] = self.object_angvel

        return obs_buf

    def set_friction(self, asset, value, num_envs):
        materials = asset.root_physx_view.get_material_properties()
        materials[..., 0] = value  # Static friction.
        materials[..., 1] = value  # Dynamic friction.
        env_ids = torch.arange(num_envs, device="cpu")
        asset.root_physx_view.set_material_properties(materials, env_ids)

    def set_com(self, asset, value, num_envs):
        coms = asset.root_physx_view.get_coms().clone()
        coms[:, :3] += value
        env_ids = torch.arange(num_envs, device="cpu")
        asset.root_physx_view.set_coms(coms, env_ids)

    def set_mass(self, asset, value, num_envs):
        env_ids = torch.arange(num_envs, device="cpu")
        asset.root_physx_view.set_masses(value, env_ids)


@torch.jit.script
def unscale(x, lower, upper):
    return (2.0 * x - upper - lower) / (upper - lower)


@torch.jit.script
def compute_rewards(
    rotate_reward: torch.Tensor,
    rotate_reward_scale: float,
    object_linvel_penalty: torch.Tensor,
    object_linvel_penalty_scale: float,
    pos_diff_penalty: torch.Tensor,
    pos_diff_penalty_scale: float,
    torque_penalty: torch.Tensor,
    torque_penalty_scale: float,
    work_penalty: torch.Tensor,
    work_penalty_scale: float,
    object_pos_diff: torch.Tensor,
    object_pos_reward_scale: float,
):
    reward = rotate_reward * rotate_reward_scale
    reward += object_linvel_penalty * object_linvel_penalty_scale
    reward += pos_diff_penalty * pos_diff_penalty_scale
    reward += torque_penalty * torque_penalty_scale
    reward += work_penalty * work_penalty_scale
    reward += object_pos_diff * object_pos_reward_scale
    return reward


@torch.jit.script
def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    B = q.shape[0]
    R = torch.zeros((B, 3, 3), device=q.device, dtype=q.dtype)

    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)

    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)

    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


@torch.jit.script
def get_random_rotation(env_ids: torch.Tensor, device: str) -> torch.Tensor:
    N = env_ids.shape[0]

    u1 = torch.rand(N, device=device)
    u2 = torch.rand(N, device=device) * 2.0 * torch.pi
    u3 = torch.rand(N, device=device) * 2.0 * torch.pi
    q1 = torch.sqrt(1.0 - u1) * torch.sin(u2)
    q2 = torch.sqrt(1.0 - u1) * torch.cos(u2)
    q3 = torch.sqrt(u1) * torch.sin(u3)
    q4 = torch.sqrt(u1) * torch.cos(u3)
    q_rand = torch.stack([q4, q1, q2, q3], dim=-1)

    return q_rand


@torch.jit.script
def apply_random_rotation_with_center(
    qs_init: torch.Tensor,
    pos_init: torch.Tensor,
    center: torch.Tensor,
    q_rand: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    qs_new = quat_mul(q_rand, qs_init)

    R = quat_to_rotmat(q_rand)
    offset = pos_init - center
    new_offset = torch.bmm(R, offset.unsqueeze(-1)).squeeze(-1)
    pos_new = new_offset + center

    return qs_new, pos_new


@torch.jit.script
def rotate_axis_by_quat(axis: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    axis_q = torch.cat([torch.zeros(axis.shape[:-1] + (1,), device=axis.device), axis], dim=-1)
    quat_conj = quat_conjugate(quat)
    rotated_q = quat_mul(quat_mul(quat, axis_q), quat_conj)
    return rotated_q[..., 1:]

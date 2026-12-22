"""DirectRLEnv for SZTU_FSR213Humanoid velocity tracking in Isaac Lab 3.0."""

from __future__ import annotations

import torch
import warp as wp
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse

from .reference_gait import compute_reference_joints
from ..robots.biped import JOINT_NAMES, SZTU_FSR213HumanoidEnvCfg


def _t(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, wp.array):
        return wp.to_torch(x)
    if hasattr(x, "warp"):
        return wp.to_torch(x.warp)
    if hasattr(x, "torch"):
        v = x.torch
        return v if isinstance(v, torch.Tensor) else wp.to_torch(v)
    return torch.as_tensor(x)


def compute_reward_from_state(
    state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    cmd: torch.Tensor,
    cfg: SZTU_FSR213HumanoidEnvCfg,
    dt: float,
    feet_force_excess: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fully differentiable per-step velocity-tracking reward.

    Shared verbatim between real Isaac Sim PhysX step() and SuperMimic
    imagined BPTT rollouts through the learned differentiable world model.

    state layout (30 dims):
      0:3   base_lin_vel (body frame)
      3:6   base_ang_vel (body frame)
      6:9   projected_gravity (body frame)
      9:10  base_height (world z)
      10:20 dof_pos_rel (joint_pos - default_joint_pos)
      20:30 dof_vel
    """
    lin_vel = state[:, 0:3]
    ang_vel = state[:, 3:6]
    proj_grav = state[:, 6:9]
    base_h = state[:, 9]
    dof_pos_rel = state[:, 10:20]
    dof_vel = state[:, 20:30]

    # Pure exponential velocity tracking (modern Unitree/Booster/Isaac Lab standard — no anti-freeride kink)
    lin_vel_err = torch.sum(torch.square(cmd[:, :2] - lin_vel[:, :2]), dim=-1)
    r_lin = torch.exp(-lin_vel_err / cfg.tracking_sigma)

    ang_vel_err = torch.square(cmd[:, 2] - ang_vel[:, 2])
    r_ang = torch.exp(-ang_vel_err / cfg.tracking_sigma)

    # Orientation & height stability
    r_orient = torch.sum(torch.square(proj_grav[:, :2]), dim=-1)
    r_height = torch.square(base_h - cfg.base_height_target)
    r_ang_xy = torch.sum(torch.square(ang_vel[:, :2]), dim=-1)
    r_lin_z = torch.square(lin_vel[:, 2])

    # Constant mild hip yaw/roll posture regularization (J_L0, J_L1, J_R0, J_R1 -> indices 0, 1, 5, 6)
    # No legacy command-dependent vy/vw gating hack.
    hip_err = dof_pos_rel[:, [0, 1, 5, 6]]
    r_hip = torch.sum(torch.square(hip_err), dim=-1)

    # Gentle L1 stand-still posture term at near-zero commands
    cmd_norm = torch.sqrt(torch.sum(torch.square(cmd[:, :3]), dim=-1) + 1e-6)
    is_static = (cmd_norm <= cfg.cmd_dead).float()
    r_stand = torch.sum(torch.abs(dof_pos_rel), dim=-1) * is_static

    # Smoothness
    r_act_rate = torch.sum(torch.square(action - last_action), dim=-1)

    rew = (
        cfg.rew_alive
        + cfg.rew_tracking_lin_vel * r_lin
        + cfg.rew_tracking_ang_vel * r_ang
        + cfg.rew_orientation * r_orient
        + cfg.rew_base_height * r_height
        + cfg.rew_ang_vel_xy * r_ang_xy
        + cfg.rew_lin_vel_z * r_lin_z
        + cfg.rew_hip_pos * r_hip
        + cfg.rew_stand_still * r_stand
        + cfg.rew_action_rate * r_act_rate
    )

    if feet_force_excess is not None:
        rew = rew + cfg.rew_feet_contact_force * feet_force_excess

    return rew * dt


class SZTU_FSR213HumanoidEnv(DirectRLEnv):
    """Vectorized GPU velocity-tracking env for headless SZTU_FSR213Humanoid."""

    cfg: SZTU_FSR213HumanoidEnvCfg

    def __init__(self, cfg: SZTU_FSR213HumanoidEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Resolve joint and body ordering explicitly so obs/act/gait contact always match
        self._joint_ids, _ = self.robot.find_joints(JOINT_NAMES, preserve_order=True)
        self._feet_ids, _ = self.contact_sensor.find_bodies(["L4_Link_ankle", "R4_Link_ankle"], preserve_order=True)
        self._base_ids, _ = self.contact_sensor.find_bodies("base_link")
        self._robot_feet_ids, _ = self.robot.find_bodies(["L4_Link_ankle", "R4_Link_ankle"], preserve_order=True)

        self.default_joint_pos = _t(self.robot.data.default_joint_pos)[:, self._joint_ids].clone()
        self.commands = torch.zeros(self.num_envs, 3, device=self.device)
        self.actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.cmd_time_left = torch.zeros(self.num_envs, device=self.device)
        self.push_timer = torch.zeros(self.num_envs, device=self.device)
        self.motor_strength = torch.ones(self.num_envs, self.cfg.action_space, device=self.device)
        # v6_sim2real: per-env randomized CAN latency (0 or 1 step), encoder zero offset & IMU tilt bias
        self.action_delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.joint_pos_bias = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self.gravity_bias = torch.zeros(self.num_envs, 3, device=self.device)
        self._env_origin_z = torch.zeros(self.num_envs, device=self.device)

        self.feet_air_time = torch.zeros(self.num_envs, len(self._feet_ids), device=self.device)
        self.last_contacts = torch.zeros(self.num_envs, len(self._feet_ids), dtype=torch.bool, device=self.device)
        self.last_dof_vel = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self.gait_phase = torch.zeros(self.num_envs, device=self.device)

        # Pre-allocated world gravity unit vector for flat-feet orientation penalty
        self._grav_vec_feet = torch.zeros(self.num_envs, len(self._robot_feet_ids), 3, device=self.device)
        self._grav_vec_feet[:, :, 2] = -1.0

        # Soft joint position limits for out-of-limit penalty
        limits = _t(self.robot.data.soft_joint_pos_limits)[:, self._joint_ids, :]
        self.dof_pos_low = limits[0, :, 0].clone()
        self.dof_pos_high = limits[0, :, 1].clone()

        self.wm_state = torch.zeros(self.num_envs, self.cfg.state_space, device=self.device)
        self._wm_state_dirty = True
        self.last_feet_force_excess = torch.zeros(self.num_envs, device=self.device)

    def _setup_scene(self):
        self.robot = self.scene["robot"]
        self.contact_sensor = self.scene["contact_sensor"]
        self.terrain = self.scene.terrain

    def _sample_commands(self, env_ids: torch.Tensor):
        n = len(env_ids)
        if n == 0:
            return
        cmd = torch.empty(n, 3, device=self.device)
        cmd[:, 0].uniform_(*self.cfg.cmd_lin_vel_x)
        cmd[:, 1].uniform_(*self.cfg.cmd_lin_vel_y)
        cmd[:, 2].uniform_(*self.cfg.cmd_ang_vel_yaw)

        # Zero-velocity stop commands
        stop_mask = torch.rand(n, device=self.device) < self.cfg.stop_rate
        cmd[stop_mask] = 0.0

        self.commands[env_ids] = cmd
        self.cmd_time_left[env_ids] = self.cfg.cmd_resample_time_s

    def _pre_physics_step(self, actions: torch.Tensor):
        self._wm_state_dirty = True
        self.last_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        clip = self.cfg.clip_actions
        self.actions = torch.clamp(actions, -clip, clip)
        # Apply per-env action delay (0 or 1 policy step = 0 / 20 ms control/CAN latency)
        if self.cfg.enable_sim2real_dr and self.cfg.action_delay_max_steps > 0:
            delayed = torch.where(
                (self.action_delay_steps > 0).unsqueeze(-1),
                self.last_actions,
                self.actions,
            )
        else:
            delayed = self.actions
        act_noisy = delayed
        if self.cfg.action_noise_std > 0.0:
            act_noisy = act_noisy + torch.randn_like(act_noisy) * self.cfg.action_noise_std
        targets = self.default_joint_pos + self.cfg.action_scale * (act_noisy * self.motor_strength)
        self._processed_targets = targets

        # Advance command timer and resample before physics/rewards so rewards & obs stay synced
        self.cmd_time_left -= self.step_dt
        resample_ids = (self.cmd_time_left <= 0.0).nonzero(as_tuple=False).squeeze(-1)
        if len(resample_ids) > 0:
            self._sample_commands(resample_ids)

        # Advance gait clock when moving; freeze at neutral (0) when cmd == 0
        is_moving = torch.norm(self.commands[:, :3], dim=-1) > self.cfg.cmd_dead
        phase_inc = self.step_dt / self.cfg.gait_cycle_time_s
        self.gait_phase = torch.where(
            is_moving, (self.gait_phase + phase_inc) % 1.0, torch.zeros_like(self.gait_phase)
        )

        # Random linear + angular disturbance pushes for strong balance recovery
        if self.cfg.enable_push:
            self.push_timer += self.step_dt
            push_ids = (self.push_timer >= self.cfg.push_interval_s).nonzero(as_tuple=False).squeeze(-1)
            if len(push_ids) > 0:
                self.push_timer[push_ids] = 0.0
                vel = _t(self.robot.data.root_vel_w)[push_ids].clone()
                vel[:, :2] += torch.empty(len(push_ids), 2, device=self.device).uniform_(
                    -self.cfg.max_push_vel_xy, self.cfg.max_push_vel_xy
                )
                vel[:, 3:6] += torch.empty(len(push_ids), 3, device=self.device).uniform_(
                    -self.cfg.max_push_ang_vel, self.cfg.max_push_ang_vel
                )
                self.robot.write_root_velocity_to_sim(vel, env_ids=push_ids)

    def _apply_action(self):
        self.robot.set_joint_position_target(self._processed_targets, joint_ids=self._joint_ids)

    def _build_wm_state(self) -> torch.Tensor:
        data = self.robot.data
        lin_vel = _t(data.root_lin_vel_b)
        ang_vel = _t(data.root_ang_vel_b)
        proj_grav = _t(data.projected_gravity_b)
        base_h = _t(data.root_pos_w)[:, 2:3] - self._env_origin_z.unsqueeze(-1)
        dof_pos_rel = _t(data.joint_pos)[:, self._joint_ids] - self.default_joint_pos
        dof_vel = _t(data.joint_vel)[:, self._joint_ids]
        return torch.cat([lin_vel, ang_vel, proj_grav, base_h, dof_pos_rel, dof_vel], dim=-1)

    def _get_observations(self) -> dict:
        if self._wm_state_dirty:
            self.wm_state = self._build_wm_state()
            self._wm_state_dirty = False

        ang_vel_clean = self.wm_state[:, 3:6] * self.cfg.obs_scale_ang_vel
        proj_grav_clean = self.wm_state[:, 6:9]
        cmd_scaled = torch.cat(
            [
                self.commands[:, :2] * self.cfg.obs_scale_lin_vel,
                self.commands[:, 2:3] * self.cfg.obs_scale_ang_vel,
            ],
            dim=-1,
        )
        dof_pos_clean = self.wm_state[:, 10:20] * self.cfg.obs_scale_dof_pos
        dof_vel_clean = self.wm_state[:, 20:30] * self.cfg.obs_scale_dof_vel

        if self.cfg.add_obs_noise:
            ang_vel = ang_vel_clean + (2 * torch.rand_like(ang_vel_clean) - 1) * self.cfg.noise_ang_vel * self.cfg.obs_scale_ang_vel
            proj_grav = proj_grav_clean + (2 * torch.rand_like(proj_grav_clean) - 1) * self.cfg.noise_gravity
            dof_pos_rel = dof_pos_clean + (2 * torch.rand_like(dof_pos_clean) - 1) * self.cfg.noise_dof_pos
            dof_vel = dof_vel_clean + (2 * torch.rand_like(dof_vel_clean) - 1) * self.cfg.noise_dof_vel * self.cfg.obs_scale_dof_vel
        else:
            ang_vel = ang_vel_clean
            proj_grav = proj_grav_clean
            dof_pos_rel = dof_pos_clean
            dof_vel = dof_vel_clean

        if self.cfg.enable_sim2real_dr:
            proj_grav = proj_grav + self.gravity_bias
            dof_pos_rel = dof_pos_rel + self.joint_pos_bias

        # Gait clock synced with self.gait_phase (advanced in _pre_physics_step, reset in _reset_idx)
        is_moving = torch.norm(self.commands[:, :3], dim=-1) > self.cfg.cmd_dead
        sin_p = torch.where(is_moving, torch.sin(2.0 * torch.pi * self.gait_phase), torch.zeros_like(self.gait_phase))
        cos_p = torch.where(is_moving, torch.cos(2.0 * torch.pi * self.gait_phase), torch.ones_like(self.gait_phase))
        gait_clock = torch.stack([sin_p, cos_p], dim=-1)

        # Actor proprioceptive observation (real-robot-available, noisy, NO base_lin_vel)
        obs = torch.cat([ang_vel, proj_grav, cmd_scaled, dof_pos_rel, dof_vel, self.actions, gait_clock], dim=-1)
        obs = torch.clamp(obs, -100.0, 100.0)

        # Asymmetric Critic privileged observation (Unitree/Booster standard: clean base_lin_vel + contacts + motor_strength)
        forces = _t(self.contact_sensor.data.net_forces_w)[:, self._feet_ids, 2]
        contacts_f = (forces > self.cfg.touch_thr).float()
        lin_vel_scaled = self.wm_state[:, 0:3] * self.cfg.obs_scale_lin_vel
        critic_obs = torch.cat(
            [
                ang_vel_clean,
                proj_grav_clean,
                cmd_scaled,
                dof_pos_clean,
                dof_vel_clean,
                self.actions,
                gait_clock,
                lin_vel_scaled,
                contacts_f,
                self.motor_strength,
            ],
            dim=-1,
        )
        critic_obs = torch.clamp(critic_obs, -100.0, 100.0)

        self.extras["wm_state"] = self.wm_state
        self.extras["commands"] = self.commands
        return {"policy": obs, "critic": critic_obs}

    def _get_rewards(self) -> torch.Tensor:
        self.wm_state = self._build_wm_state()
        self._wm_state_dirty = False

        net_forces_w = _t(self.contact_sensor.data.net_forces_w)
        forces = net_forces_w[:, self._feet_ids, :]
        force_norm = torch.norm(forces, dim=-1)
        feet_excess = torch.sum(torch.clamp(force_norm - self.cfg.max_contact_force, min=0.0), dim=-1)
        self.last_feet_force_excess = feet_excess

        # Base smooth velocity-tracking + stability rewards
        rew = compute_reward_from_state(
            self.wm_state,
            self.actions,
            self.last_actions,
            self.commands,
            self.cfg,
            self.step_dt,
            feet_force_excess=feet_excess,
        )

        # Contact tracking: true touchdown frame ONLY (feet_air_time grows while airborne, resets on contact)
        in_contact = forces[:, :, 2] > self.cfg.touch_thr
        first_contact = in_contact & (~self.last_contacts) & (self.feet_air_time > 0.0)

        cmd_norm = torch.norm(self.commands[:, :3], dim=-1)
        is_moving_cmd = cmd_norm > self.cfg.cmd_dead
        is_static = (~is_moving_cmd).float()
        is_moving = is_moving_cmd.float()

        # Agile alternating stepping when moving (guided by gait clock; clamped to prevent hop-cheating)
        air_time_err = torch.clamp(self.feet_air_time - self.cfg.target_air_time, min=-0.3, max=0.2)
        rew_air_time = torch.sum(air_time_err * first_contact.float(), dim=-1) * is_moving

        # Update air time after reward calculation so first_contact sees full airborne duration
        self.feet_air_time = torch.where(
            in_contact, torch.zeros_like(self.feet_air_time), self.feet_air_time + self.step_dt
        )
        self.last_contacts.copy_(in_contact)

        # Pure Unitree/Booster gait phase contact matching:
        #   moving: left stance when sin(2*pi*phi) >= -overlap, right stance when sin <= +overlap
        #   cmd==0: desired contact mask is strictly [1, 1] (both feet planted!)
        s_phase = torch.sin(2.0 * torch.pi * self.gait_phase)
        ov = self.cfg.gait_stance_overlap
        des_l_move = (s_phase >= -ov).float()
        des_r_move = (s_phase <= ov).float()
        des_contact = torch.stack(
            [
                is_moving * des_l_move + is_static * 1.0,
                is_moving * des_r_move + is_static * 1.0,
            ],
            dim=-1,
        )
        rew_gait_contact = (in_contact.float() == des_contact).float().mean(dim=-1)

        # Flat-feet orientation penalty (projected gravity xy in each foot frame)
        feet_quat_w = _t(self.robot.data.body_quat_w)[:, self._robot_feet_ids, :]
        feet_proj_grav = quat_apply_inverse(feet_quat_w, self._grav_vec_feet)
        rew_feet_orient = torch.sum(torch.square(feet_proj_grav[:, :, :2]), dim=(1, 2))

        # Foot slip penalty while in contact
        feet_vel_w = _t(self.robot.data.body_lin_vel_w)[:, self._robot_feet_ids, :2]
        rew_slip = torch.sum(torch.sum(torch.square(feet_vel_w), dim=-1) * in_contact.float(), dim=-1)

        # Joint acceleration penalty + soft joint position limit penalty (reusing wm_state)
        dof_vel = self.wm_state[:, 20:30]
        dof_acc = (dof_vel - self.last_dof_vel) / self.step_dt
        rew_dof_acc = torch.sum(torch.square(dof_acc), dim=-1)
        self.last_dof_vel.copy_(dof_vel)

        dof_pos = self.wm_state[:, 10:20] + self.default_joint_pos
        out_of_limits = -(dof_pos - self.dof_pos_low).clip(max=0.0) + (dof_pos - self.dof_pos_high).clip(min=0.0)
        rew_dof_lim = torch.sum(out_of_limits, dim=-1)

        # v2_graceful smoothness & zero-speed jitter suppression
        rew_act_smooth = torch.sum(
            torch.square(self.actions - 2.0 * self.last_actions + self.last_last_actions), dim=-1
        )
        rew_dof_vel = torch.sum(torch.square(dof_vel), dim=-1)
        torques = _t(self.robot.data.applied_torque)[:, self._joint_ids]
        rew_torques = torch.sum(torch.square(torques), dim=-1)
        rew_ankle_tau = torch.sum(torch.square(torques[:, [4, 9]]), dim=-1)
        lin_vel = self.wm_state[:, 0:3]
        ang_vel = self.wm_state[:, 3:6]
        rew_stand_vel = (
            torch.sum(torch.square(lin_vel[:, :2]), dim=-1) + torch.square(ang_vel[:, 2])
        ) * is_static

        # Open Duck-style analytic IK reference gait imitation (graceful swing/stance & clean standing)
        rew_imit = torch.zeros(self.num_envs, device=self.device)
        if self.cfg.use_imitation:
            q_ref = compute_reference_joints(
                self.commands,
                self.gait_phase,
                cycle_time_s=self.cfg.gait_cycle_time_s,
                cmd_dead=self.cfg.cmd_dead,
                foot_lift_m=self.cfg.imitation_foot_lift_m,
                default_q=self.default_joint_pos,
            )
            q_err_sq = torch.sum(torch.square(dof_pos - q_ref), dim=-1)
            rew_imit = torch.exp(-q_err_sq / self.cfg.imitation_sigma_q)

        extra = (
            self.cfg.rew_feet_air_time * rew_air_time
            + self.cfg.rew_gait_contact * rew_gait_contact
            + self.cfg.rew_feet_orientation * rew_feet_orient
            + self.cfg.rew_foot_slip * rew_slip
            + self.cfg.rew_dof_acc * rew_dof_acc
            + self.cfg.rew_dof_pos_limit * rew_dof_lim
            + self.cfg.rew_action_smoothness * rew_act_smooth
            + self.cfg.rew_dof_vel * rew_dof_vel
            + self.cfg.rew_torques * rew_torques
            + self.cfg.rew_ankle_torque * rew_ankle_tau
            + self.cfg.rew_stand_vel * rew_stand_vel
            + self.cfg.rew_imitation_q * rew_imit
        ) * self.step_dt

        rew = rew + extra
        died = self._check_died(
            proj_grav=self.wm_state[:, 6:9],
            base_h=self.wm_state[:, 9],
            net_forces_w=net_forces_w,
        )
        rew = rew + self.cfg.rew_termination * died.float()
        return rew

    def _check_died(
        self,
        proj_grav: torch.Tensor | None = None,
        base_h: torch.Tensor | None = None,
        net_forces_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if proj_grav is None:
            proj_grav = _t(self.robot.data.projected_gravity_b)
        if base_h is None:
            base_h = _t(self.robot.data.root_pos_w)[:, 2] - self._env_origin_z
        if net_forces_w is None:
            net_forces_w = _t(self.contact_sensor.data.net_forces_w)
        # Upright is projected_gravity_b ≈ [0, 0, -1] (sign-agnostic check)
        tilted = torch.abs(proj_grav[:, 2]) < 0.4
        too_low = base_h < self.cfg.min_base_height
        base_contact = torch.any(
            torch.norm(net_forces_w[:, self._base_ids, :], dim=-1) > 10.0,
            dim=-1,
        )
        return tilted | too_low | base_contact

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        died = self._check_died()
        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or (isinstance(env_ids, slice) and env_ids == slice(None)):
            super()._reset_idx(slice(None))
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            env_ids_t = _t(env_ids).long()
            if len(env_ids_t) == self.num_envs:
                super()._reset_idx(slice(None))
                env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            else:
                super()._reset_idx(env_ids_t)
                env_ids = env_ids_t

        n = len(env_ids)
        drs = _t(self.robot.data.default_root_state)
        eo = _t(self.terrain.env_origins)
        default_root = drs[env_ids].clone()
        if eo.shape[0] == self.num_envs:
            orig_xyz = eo[env_ids]
        else:
            orig_xyz = _t(self.scene.env_origins)[env_ids]
        self._env_origin_z[env_ids] = orig_xyz[:, 2]
        default_root[:, :3] += orig_xyz
        # Extra z clearance so feet never spawn inside ±1.2 cm rough terrain bumps
        default_root[:, 2] += torch.empty(n, device=self.device).uniform_(0.004, 0.022)
        self.robot.write_root_pose_to_sim(default_root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root[:, 7:], env_ids)

        jp = self.default_joint_pos[env_ids].clone()
        jp += torch.empty_like(jp).uniform_(-0.05, 0.05)
        jv = torch.zeros_like(jp)
        self.robot.write_joint_state_to_sim(jp, jv, joint_ids=self._joint_ids, env_ids=env_ids)

        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_last_actions[env_ids] = 0.0
        self.push_timer[env_ids] = torch.empty(n, device=self.device).uniform_(0.0, self.cfg.push_interval_s)
        self.feet_air_time[env_ids] = 0.0
        self.last_contacts[env_ids] = False
        self.last_dof_vel[env_ids] = 0.0
        self.gait_phase[env_ids] = torch.empty(n, device=self.device).uniform_(0.0, 1.0)
        self.motor_strength[env_ids] = torch.empty(
            n, self.cfg.action_space, device=self.device
        ).uniform_(*self.cfg.motor_strength_range)
        if self.cfg.enable_sim2real_dr:
            delay_p = getattr(self.cfg, "action_delay_prob", 0.5)
            self.action_delay_steps[env_ids] = (
                torch.rand(n, device=self.device) < delay_p
            ).long() * self.cfg.action_delay_max_steps
            if self.cfg.joint_pos_bias_range > 0.0:
                self.joint_pos_bias[env_ids] = torch.empty(
                    n, self.cfg.action_space, device=self.device
                ).uniform_(-self.cfg.joint_pos_bias_range, self.cfg.joint_pos_bias_range)
            else:
                self.joint_pos_bias[env_ids] = 0.0
            if self.cfg.gravity_bias_range > 0.0:
                self.gravity_bias[env_ids, :2] = torch.empty(
                    n, 2, device=self.device
                ).uniform_(-self.cfg.gravity_bias_range, self.cfg.gravity_bias_range)
            else:
                self.gravity_bias[env_ids, :2] = 0.0
            self.gravity_bias[env_ids, 2] = 0.0
        else:
            self.action_delay_steps[env_ids] = 0
            self.joint_pos_bias[env_ids] = 0.0
            self.gravity_bias[env_ids] = 0.0
        self._sample_commands(env_ids)
        self.cmd_time_left[env_ids] = torch.empty(n, device=self.device).uniform_(
            self.step_dt, self.cfg.cmd_resample_time_s
        )
        self._wm_state_dirty = True

    @torch.no_grad()
    def build_obs_from_state(
        self,
        state: torch.Tensor,
        cmd: torch.Tensor,
        last_action: torch.Tensor,
        gait_phase: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Utility for building noise-free 41-dim obs inside SuperMimic world-model rollouts."""
        return build_obs_from_state_diff(state, cmd, last_action, self.cfg, gait_phase=gait_phase)


def build_obs_from_state_diff(
    state: torch.Tensor,
    cmd: torch.Tensor,
    last_action: torch.Tensor,
    cfg: SZTU_FSR213HumanoidEnvCfg,
    gait_phase: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable 41-dim obs builder matching SZTU_FSR213HumanoidEnv._get_observations()."""
    ang_vel = state[:, 3:6] * cfg.obs_scale_ang_vel
    proj_grav = state[:, 6:9]
    cmd_scaled = torch.cat(
        [
            cmd[:, :2] * cfg.obs_scale_lin_vel,
            cmd[:, 2:3] * cfg.obs_scale_ang_vel,
        ],
        dim=-1,
    )
    dof_pos_rel = state[:, 10:20] * cfg.obs_scale_dof_pos
    dof_vel = state[:, 20:30] * cfg.obs_scale_dof_vel
    if gait_phase is None:
        zeros = torch.zeros(state.shape[0], 1, device=state.device, dtype=state.dtype)
        ones = torch.ones(state.shape[0], 1, device=state.device, dtype=state.dtype)
        gait_clock = torch.cat([zeros, ones], dim=-1)
    else:
        is_moving = torch.norm(cmd[:, :3], dim=-1) > cfg.cmd_dead
        sin_p = torch.where(is_moving, torch.sin(2.0 * torch.pi * gait_phase), torch.zeros_like(gait_phase))
        cos_p = torch.where(is_moving, torch.cos(2.0 * torch.pi * gait_phase), torch.ones_like(gait_phase))
        gait_clock = torch.stack([sin_p, cos_p], dim=-1)
    obs = torch.cat([ang_vel, proj_grav, cmd_scaled, dof_pos_rel, dof_vel, last_action, gait_clock], dim=-1)
    return torch.clamp(obs, -100.0, 100.0)

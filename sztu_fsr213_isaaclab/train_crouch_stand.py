"""Hardware-safe two-foot crouch-to-stand policy for headless SZTU_FSR213Humanoid.

Designed specifically to protect real 12/20 Nm actuators and ankles:
  - 100% two-foot planted squat resets (shallow to deep flat-foot crouch, zero lying poses).
  - Zero external pulling assist from iteration 0.
  - Exact FK-matched zero-drop spawn heights (no t=0 floor slam).
  - Explicit gentle rise-speed cap (|vz| <= 0.12 m/s), strict foot force cap (60 N/foot),
    strong torque / dof_vel / dof_acc / action_rate / action_smoothness penalties.
  - Fall termination keeps the robot upright on both flat feet with dead-still handoff pose.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SZTU_FSR213Humanoid gentle crouch-to-stand training")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_iterations", type=int, default=800)
parser.add_argument("--num_steps_per_env", type=int, default=24)
parser.add_argument("--experiment_name", type=str, default="sztu_fsr213_crouch_stand")
parser.add_argument("--run_name", type=str, default="crouch_stand_v1")
parser.add_argument("--resume", type=str, default="", help="Path to .pt checkpoint to resume training")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no_export_onnx", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab.envs import DirectRLEnv
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sztu_fsr213_isaaclab.sztu_fsr213_cfg import JOINT_NAMES, SZTU_FSR213HumanoidEnvCfg
from sztu_fsr213_isaaclab.sztu_fsr213_env import _t


def _euler_to_quat_xyzw(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Convert ZYX Euler angles (rad) to (x, y, z, w) quaternion."""
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return torch.stack([x, y, z, w], dim=-1)


@configclass
class SZTU_FSR213CrouchStandEnvCfg(SZTU_FSR213HumanoidEnvCfg):
    episode_length_s = 6.0
    decimation = 4
    action_scale = 0.40          # +/- 1.00 rad covers default (-1.12) to deep crouch (-2.08)
    clip_actions = 2.5
    action_space = 10
    observation_space = 36       # ang_vel(3) + proj_grav(3) + dof_pos_rel(10) + dof_vel(10) + last_act(10)
    critic_obs_space = 52        # actor(36) + base_h(1) + lin_vel(3) + feet_contacts(2) + motor_strength(10)
    state_space = 30

    # Mild push during stand-up / hold for real-world robustness
    enable_push = True
    push_interval_s = 3.5
    max_push_vel_xy = 0.15
    max_push_ang_vel = 0.10

    # Hardware-safe targets & limits
    target_stand_height = 0.313
    max_rise_speed_z = 0.12      # m/s gentle quasi-static stand-up
    max_foot_force_n = 60.0      # N per foot (120 N total ~= 1.37x mg=87.5 N)
    min_base_height = 0.15
    touch_thr = 8.0              # N


class SZTU_FSR213CrouchStandEnv(DirectRLEnv):
    cfg: SZTU_FSR213CrouchStandEnvCfg

    def __init__(self, cfg: SZTU_FSR213CrouchStandEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._joint_ids, _ = self.robot.find_joints(JOINT_NAMES, preserve_order=True)
        self._feet_ids, _ = self.contact_sensor.find_bodies(["L4_Link_ankle", "R4_Link_ankle"], preserve_order=True)
        self._robot_feet_ids, _ = self.robot.find_bodies(["L4_Link_ankle", "R4_Link_ankle"], preserve_order=True)

        self.default_joint_pos = _t(self.robot.data.default_joint_pos)[:, self._joint_ids].clone()
        # Verified in MuJoCo FK: flat foot, inside 0.9x soft limits, z_root_sole_touch = 0.2155 m
        self._deep_crouch_q = torch.tensor(
            [0.0, 0.08, 1.12, -2.08, -0.96, 0.0, -0.08, -1.12, 2.08, 0.96],
            device=self.device,
        )

        self.actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self.motor_strength = torch.ones(self.num_envs, self.cfg.action_space, device=self.device)
        self.push_timer = torch.zeros(self.num_envs, device=self.device)

        self._grav_vec_feet = torch.zeros(self.num_envs, len(self._robot_feet_ids), 3, device=self.device)
        self._grav_vec_feet[:, :, 2] = -1.0

        limits = _t(self.robot.data.soft_joint_pos_limits)[:, self._joint_ids, :]
        self.dof_pos_low = limits[0, :, 0].clone()
        self.dof_pos_high = limits[0, :, 1].clone()

    def _setup_scene(self):
        self.robot = self.scene["robot"]
        self.contact_sensor = self.scene["contact_sensor"]
        self.terrain = self.scene.terrain

    def _pre_physics_step(self, actions: torch.Tensor):
        self.last_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        clip = self.cfg.clip_actions
        self.actions = torch.clamp(actions, -clip, clip)
        act_noisy = self.actions
        if self.cfg.action_noise_std > 0.0:
            act_noisy = act_noisy + torch.randn_like(act_noisy) * self.cfg.action_noise_std
        self._processed_targets = self.default_joint_pos + self.cfg.action_scale * (act_noisy * self.motor_strength)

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

    def _get_observations(self) -> dict:
        data = self.robot.data
        lin_vel = _t(data.root_lin_vel_b)
        ang_vel_clean = _t(data.root_ang_vel_b) * self.cfg.obs_scale_ang_vel
        proj_grav_clean = _t(data.projected_gravity_b)
        base_h = _t(data.root_pos_w)[:, 2:3]
        dof_pos_clean = (_t(data.joint_pos)[:, self._joint_ids] - self.default_joint_pos) * self.cfg.obs_scale_dof_pos
        dof_vel_clean = _t(data.joint_vel)[:, self._joint_ids] * self.cfg.obs_scale_dof_vel

        if self.cfg.add_obs_noise:
            ang_vel = ang_vel_clean + (2 * torch.rand_like(ang_vel_clean) - 1) * self.cfg.noise_ang_vel * self.cfg.obs_scale_ang_vel
            proj_grav = proj_grav_clean + (2 * torch.rand_like(proj_grav_clean) - 1) * self.cfg.noise_gravity
            dof_pos = dof_pos_clean + (2 * torch.rand_like(dof_pos_clean) - 1) * self.cfg.noise_dof_pos
            dof_vel = dof_vel_clean + (2 * torch.rand_like(dof_vel_clean) - 1) * self.cfg.noise_dof_vel * self.cfg.obs_scale_dof_vel
        else:
            ang_vel, proj_grav, dof_pos, dof_vel = ang_vel_clean, proj_grav_clean, dof_pos_clean, dof_vel_clean

        actor_obs = torch.clamp(torch.cat([ang_vel, proj_grav, dof_pos, dof_vel, self.actions], dim=-1), -100.0, 100.0)

        forces = _t(self.contact_sensor.data.net_forces_w)[:, self._feet_ids, 2]
        contacts_f = (forces > self.cfg.touch_thr).float()
        critic_obs = torch.clamp(
            torch.cat(
                [
                    ang_vel_clean,
                    proj_grav_clean,
                    dof_pos_clean,
                    dof_vel_clean,
                    self.actions,
                    base_h,
                    lin_vel * self.cfg.obs_scale_lin_vel,
                    contacts_f,
                    self.motor_strength,
                ],
                dim=-1,
            ),
            -100.0,
            100.0,
        )
        return {"policy": actor_obs, "critic": critic_obs}

    def _get_rewards(self) -> torch.Tensor:
        data = self.robot.data
        lin_vel = _t(data.root_lin_vel_b)
        ang_vel = _t(data.root_ang_vel_b)
        proj_grav = _t(data.projected_gravity_b)
        base_h = _t(data.root_pos_w)[:, 2]
        dof_pos = _t(data.joint_pos)[:, self._joint_ids]
        dof_pos_rel = dof_pos - self.default_joint_pos
        dof_vel = _t(data.joint_vel)[:, self._joint_ids]
        torques = _t(data.applied_torque)[:, self._joint_ids]

        # Standing progress + gentle handoff pose
        r_alive = 0.5
        r_upright = -4.0 * torch.sum(torch.square(proj_grav[:, :2]), dim=-1)
        r_ang_xy = -0.15 * torch.sum(torch.square(ang_vel[:, :2]), dim=-1)
        h_err = base_h - self.cfg.target_stand_height
        h_prog = torch.clamp((base_h - 0.20) / (self.cfg.target_stand_height - 0.20), 0.0, 1.05)
        r_height = 3.5 * torch.exp(-torch.square(h_err / 0.05)) + 2.0 * h_prog
        r_pose = 1.5 * torch.exp(-torch.sum(torch.square(dof_pos_rel), dim=-1) / 0.35)

        # Dead-still zero-drift once near full standing height
        is_up = (base_h > 0.295).float()
        r_still = -1.5 * (torch.sum(torch.square(lin_vel[:, :2]), dim=-1) + torch.square(ang_vel[:, 2])) * is_up

        # Explicit gentle rise/drop velocity cap (prevents explosive jumping or knee snapping)
        vz_excess = torch.clamp(torch.abs(lin_vel[:, 2]) - self.cfg.max_rise_speed_z, min=0.0)
        r_vz_cap = -20.0 * torch.square(vz_excess) - 0.5 * torch.square(lin_vel[:, 2])

        # Both feet glued flat to the floor with strict contact force cap (60 N/foot -> 120 N total)
        net_forces_w = _t(self.contact_sensor.data.net_forces_w)
        feet_f = net_forces_w[:, self._feet_ids, :]
        force_norm = torch.norm(feet_f, dim=-1)
        in_contact = feet_f[:, :, 2] > self.cfg.touch_thr
        both_feet = ((in_contact.float().sum(dim=-1)) == 2.0).float()
        r_both_feet = 1.5 * both_feet
        f_excess = torch.sum(torch.clamp(force_norm - self.cfg.max_foot_force_n, min=0.0), dim=-1)
        r_force_cap = -0.06 * f_excess

        feet_quat_w = _t(data.body_quat_w)[:, self._robot_feet_ids, :]
        feet_proj_grav = quat_apply_inverse(feet_quat_w, self._grav_vec_feet)
        r_feet_flat = -2.0 * torch.sum(torch.square(feet_proj_grav[:, :, :2]), dim=(1, 2))

        feet_vel_xy = _t(data.body_lin_vel_w)[:, self._robot_feet_ids, :2]
        r_slip = -1.0 * torch.sum(torch.sum(torch.square(feet_vel_xy), dim=-1) * in_contact.float(), dim=-1)

        # Strong hardware-protection smoothness & torque regularization
        dof_acc = (dof_vel - self.last_dof_vel) / self.step_dt
        self.last_dof_vel.copy_(dof_vel)
        out_lim = -(dof_pos - self.dof_pos_low).clip(max=0.0) + (dof_pos - self.dof_pos_high).clip(min=0.0)
        r_reg = (
            -0.08 * torch.sum(torch.square(self.actions - self.last_actions), dim=-1)
            - 0.025 * torch.sum(torch.square(self.actions - 2.0 * self.last_actions + self.last_last_actions), dim=-1)
            - 5e-4 * torch.sum(torch.square(dof_vel), dim=-1)
            - 1e-6 * torch.sum(torch.square(dof_acc), dim=-1)
            - 1.5e-4 * torch.sum(torch.square(torques), dim=-1)
            - 3.0 * torch.sum(out_lim, dim=-1)
        )

        rew = (
            r_alive + r_upright + r_ang_xy + r_height + r_pose + r_still
            + r_vz_cap + r_both_feet + r_force_cap + r_feet_flat + r_slip + r_reg
        ) * self.step_dt
        died = self._check_died(proj_grav=proj_grav, base_h=base_h)
        rew = rew - 3.0 * died.float()
        return rew

    def _check_died(self, proj_grav: torch.Tensor | None = None, base_h: torch.Tensor | None = None) -> torch.Tensor:
        if proj_grav is None:
            proj_grav = _t(self.robot.data.projected_gravity_b)
        if base_h is None:
            base_h = _t(self.robot.data.root_pos_w)[:, 2]
        return (torch.abs(proj_grav[:, 2]) < 0.55) | (base_h < self.cfg.min_base_height)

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
        eo = _t(self.terrain.env_origins)
        root = _t(self.robot.data.default_root_state)[env_ids].clone()
        root[:, :3] = eo[env_ids] if eo.shape[0] == self.num_envs else _t(self.scene.env_origins)[env_ids]

        # Sample squat depth alpha in [0, 1] biased toward deeper squats (alpha = u^0.7)
        alpha = torch.rand(n, device=self.device).pow(0.7)
        a_col = alpha.unsqueeze(-1)
        jp = (1.0 - a_col) * self.default_joint_pos[env_ids] + a_col * self._deep_crouch_q.unsqueeze(0)
        jp += torch.empty_like(jp).uniform_(-0.04, 0.04)
        jp = torch.clamp(jp, self.dof_pos_low + 0.02, self.dof_pos_high - 0.02)

        # Exact FK-fitted sole-touch height (+4 mm gentle clearance -> zero t=0 drop slam!)
        z = 0.3143 - 0.075 * alpha - 0.024 * alpha * alpha + 0.004
        roll = torch.empty(n, device=self.device).uniform_(-0.08, 0.08)
        pitch = torch.empty(n, device=self.device).uniform_(-0.08, 0.08)
        yaw = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi)

        root[:, 2] = z
        root[:, 3:7] = _euler_to_quat_xyzw(roll, pitch, yaw)
        root[:, 7:] = 0.0
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(jp, torch.zeros_like(jp), joint_ids=self._joint_ids, env_ids=env_ids)

        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_last_actions[env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.push_timer[env_ids] = torch.empty(n, device=self.device).uniform_(0.0, self.cfg.push_interval_s)
        self.motor_strength[env_ids] = torch.empty(n, 10, device=self.device).uniform_(*self.cfg.motor_strength_range)


@configclass
class SZTU_FSR213CrouchStandPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 800
    save_interval = 200
    experiment_name = "sztu_fsr213_crouch_stand"
    run_name = "crouch_stand_v1"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.6),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


def main():
    env_cfg = SZTU_FSR213CrouchStandEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed

    agent_cfg = SZTU_FSR213CrouchStandPPORunnerCfg()
    agent_cfg.seed = args_cli.seed
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.num_steps_per_env = args_cli.num_steps_per_env
    agent_cfg.experiment_name = args_cli.experiment_name
    agent_cfg.run_name = args_cli.run_name
    agent_cfg.device = args_cli.device

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = os.path.join(log_root, f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{agent_cfg.run_name}")
    os.makedirs(log_dir, exist_ok=True)
    print(f"[INFO] Logging crouch-stand run to: {log_dir}", flush=True)

    raw_env = SZTU_FSR213CrouchStandEnv(cfg=env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=env_cfg.clip_actions)

    train_cfg = agent_cfg.to_dict()
    _allowed = {"class_name", "hidden_dims", "activation", "obs_normalization", "distribution_cfg"}
    for _k in ("actor", "critic"):
        if isinstance(train_cfg.get(_k), dict):
            train_cfg[_k] = {k: v for k, v in train_cfg[_k].items() if k in _allowed}

    runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device=agent_cfg.device)
    if args_cli.resume:
        ckpt_path = os.path.abspath(args_cli.resume)
        print(f"[INFO] Resuming from checkpoint: {ckpt_path}", flush=True)
        runner.load(ckpt_path)
    t0 = time.time()
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    elapsed = time.time() - t0
    total_steps = args_cli.num_envs * args_cli.num_steps_per_env * args_cli.max_iterations
    print(
        f"[DONE] crouch_stand finished {args_cli.max_iterations} iters "
        f"({total_steps/1e6:.2f}M steps) in {elapsed:.1f}s ({total_steps/max(elapsed,1e-3):,.0f} SPS)",
        flush=True,
    )

    if not args_cli.no_export_onnx:
        export_dir = os.path.join(log_dir, "exported")
        os.makedirs(export_dir, exist_ok=True)
        onnx_path = os.path.join(export_dir, "SZTU_FSR213Humanoid_crouch_stand.onnx")
        try:
            onnx_model = runner.alg.get_policy().as_onnx(verbose=False)
            onnx_model.to("cpu")
            onnx_model.eval()
            dummy_inputs = onnx_model.get_dummy_inputs()
            torch.onnx.export(
                onnx_model,
                dummy_inputs,
                onnx_path,
                export_params=True,
                opset_version=17,
                input_names=onnx_model.input_names,
                output_names=onnx_model.output_names,
                dynamo=False,
            )
            sidecar = onnx_path + ".data"
            if os.path.exists(sidecar):
                os.remove(sidecar)
            print(f"[EXPORT] Saved self-contained ONNX to {onnx_path}", flush=True)
        except Exception as e:
            print(f"[WARN] Direct ONNX export failed ({e}), trying fallback", flush=True)
            runner.export_policy_to_onnx(export_dir, filename="SZTU_FSR213Humanoid_crouch_stand.onnx")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()

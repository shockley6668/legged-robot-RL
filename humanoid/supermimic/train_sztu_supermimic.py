"""Orthodox official SuperMimic training entry point for SZTU_FSR213Humanoid_Full.

Uses 100% unmodified HybridRobotics/supermimic (SuperMimicRunner, Dynamics(2048,2048,2048),
wm.horizon=8, ActorCriticPolicyLearner(horizon=32, gamma=0.99, lam=0.95), MultiEncoderAE
with motion + velocity tasks + latent BC, ReturnSampler, bfloat16, CUDA graphs) on mjlab.
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab.envs.mdp as mdp
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
import mjlab.envs.mdp.dr as dr
from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.env_cfgs import (
    _sensor_actor_group,
    joint_pos,
    joint_vel,
    motion_anchor_ori_b,
    motion_anchor_pos_ref,
    motion_command_window,
    root_ang_vel,
    root_lin_vel,
    root_ori,
    root_pos,
)
from supermimic.tasks.task_spec import TasksCfg, VelocityTaskCfg

from sztu_constants import SZTU_ACTION_SCALE, SZTU_ACTION_SCALE_BEYONDMIMIC, get_sztu_robot_cfg

TASK_ID = "SuperMimic-GenCoord-SZTU"
BASE_G1_TASK = "Mjlab-Tracking-Flat-Unitree-G1"


def sztu_gencoord_env_cfg(play: bool = False, action_rate_w: float = -0.35, robust: bool = False, action_scale_mode: str = "flat", push_level: str = "strong") -> ManagerBasedRlEnvCfg:
    cfg = make_tracking_env_cfg()
    cfg.scene.entities = {"robot": get_sztu_robot_cfg()}
    cfg.scene.sensors = ()

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = SZTU_ACTION_SCALE_BEYONDMIMIC if action_scale_mode == "beyondmimic" else {".*": SZTU_ACTION_SCALE}

    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.anchor_body_name = "base_link"
    motion_cmd.body_names = (
        "base_link",
        "L1_Link",
        "L3_Link",
        "L4_Link_ankle",
        "R1_Link",
        "R3_Link",
        "R4_Link_ankle",
        "torso_link",
        "L_shoulder_roll_link",
        "L_forearm_link",
        "R_shoulder_roll_link",
        "R_forearm_link",
    )

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = r"^(left|right)_foot_collision$"
    cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)
    keep_ev = {"foot_friction", "base_com", "encoder_bias"}
    if robust and push_level != "off":
        keep_ev.add("push_robot")
    cfg.events = {name: term for name, term in cfg.events.items() if name in keep_ev}
    if robust:
        if push_level == "mild":
            cfg.events["foot_friction"].params["ranges"] = (0.40, 1.25)
            cfg.events["push_robot"].interval_range_s = (3.0, 5.0)
            cfg.events["push_robot"].params["velocity_range"] = {
                "x": (-0.10, 0.10), "y": (-0.10, 0.10), "z": (-0.02, 0.02),
                "roll": (-0.08, 0.08), "pitch": (-0.08, 0.08), "yaw": (-0.12, 0.12),
            }
            kp_r, bm_r = (0.88, 1.12), (0.93, 1.07)
        else:
            cfg.events["foot_friction"].params["ranges"] = (0.35, 1.25)
            if push_level != "off":
                cfg.events["push_robot"].interval_range_s = (2.0, 4.0)
                cfg.events["push_robot"].params["velocity_range"] = {
                    "x": (-0.25, 0.25), "y": (-0.25, 0.25), "z": (-0.05, 0.05),
                    "roll": (-0.18, 0.18), "pitch": (-0.18, 0.18), "yaw": (-0.30, 0.30),
                }
            kp_r, bm_r = (0.85, 1.15), (0.92, 1.08)
        cfg.events["pd_gains"] = EventTermCfg(
            func=dr.pd_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
                "kp_range": kp_r,
                "kd_range": kp_r,
                "operation": "scale",
            },
        )
        cfg.events["body_mass"] = EventTermCfg(
            func=dr.body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                "ranges": bm_r,
                "operation": "scale",
            },
        )

    cfg.observations["actor"] = _sensor_actor_group()
    cfg.observations["full_state"] = ObservationGroupCfg(
        terms={
            "root_pos": ObservationTermCfg(func=root_pos),
            "root_ori": ObservationTermCfg(func=root_ori),
            "joint_pos": ObservationTermCfg(func=joint_pos),
            "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
            "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
            "joint_vel": ObservationTermCfg(func=joint_vel),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    cfg.observations["goal"] = ObservationGroupCfg(
        terms={
            "command": ObservationTermCfg(func=motion_command_window),
            "motion_anchor_pos_ref": ObservationTermCfg(func=motion_anchor_pos_ref),
            "motion_anchor_ori_b": ObservationTermCfg(func=motion_anchor_ori_b),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )

    cfg.rewards.pop("self_collisions", None)
    cfg.rewards["joint_limit"].weight = -2.0
    cfg.rewards["action_rate_l2"].weight = action_rate_w
    cfg.terminations.pop("ee_body_pos", None)
    # Tighter height drop threshold suitable for 0.34 m tall base_link (vs G1 0.78 m)
    cfg.terminations["anchor_pos"].params["threshold"] = 0.14
    cfg.viewer.body_name = "torso_link"

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        motion_cmd.pose_range = {}
        motion_cmd.velocity_range = {}
        motion_cmd.sampling_mode = "start"
    return cfg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--motion-dir", default=os.path.expanduser("~/bipedal_ws/supermimic_sztu/motions"))
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--max-iterations", type=int, default=2000)
    p.add_argument("--save-interval", type=int, default=400)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--run-name", default="sztu_supermimic_v1")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--replay-ratio", type=int, default=16)
    p.add_argument("--vel-slot", type=float, default=0.5)
    p.add_argument("--history-length", type=int, default=4)
    p.add_argument("--action-rate-w", type=float, default=-0.35)
    p.add_argument("--robust", action="store_true")
    p.add_argument("--vx-max", type=float, default=0.55)
    p.add_argument("--action-scale-mode", choices=["flat", "beyondmimic"], default="flat")
    p.add_argument("--push-level", choices=["off", "mild", "strong"], default="strong")
    args = p.parse_args()

    try:
        register_mjlab_task(
            task_id=TASK_ID,
            env_cfg=sztu_gencoord_env_cfg(action_rate_w=args.action_rate_w, robust=args.robust, action_scale_mode=args.action_scale_mode, push_level=args.push_level),
            play_env_cfg=sztu_gencoord_env_cfg(play=True, action_rate_w=args.action_rate_w, robust=False, action_scale_mode=args.action_scale_mode, push_level=args.push_level),
            rl_cfg=load_rl_cfg(BASE_G1_TASK),
        )
    except ValueError:
        pass

    env_cfg = sztu_gencoord_env_cfg(play=False, action_rate_w=args.action_rate_w, robust=args.robust, action_scale_mode=args.action_scale_mode, push_level=args.push_level)
    env_cfg.commands["motion"].motion_file = os.path.join(args.motion_dir, "*.npz")

    runner_cfg = SuperMimicRunnerCfg(
        run_name=args.run_name,
        representation="gencoord",
        actor_obs="proprio",
        history_length=args.history_length,
        max_iterations=args.max_iterations,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        replay_ratio=args.replay_ratio,
        slot_mix={"motion": round(1.0 - args.vel_slot, 4), "velocity": args.vel_slot},
        tasks=TasksCfg(
            velocity=VelocityTaskCfg(
                lin_vel_x_range=(-0.30, args.vx_max),
                lin_vel_y_range=(-0.28, 0.28),
                ang_vel_z_range=(-0.55, 0.55),
                window_frames=15,
                command_noise=(0.02, 0.02, 0.04),
            )
        ),
    )

    env_cfg.commands["motion"].sampling_mode = (
        "external" if runner_cfg.sampling_mode == "return" else runner_cfg.sampling_mode
    )

    device = setup_device(args.device)
    print(f"[INFO] Creating {TASK_ID} | num_envs={args.num_envs} | device={device} | motion={env_cfg.commands['motion'].motion_file}", flush=True)
    env = create_env(env_cfg, args.num_envs, device)

    runner = SuperMimicRunner(
        env=env,
        cfg=runner_cfg,
        task_id=TASK_ID,
        registry_name=None,
        device=device,
    )
    runner.run()


if __name__ == "__main__":
    main()

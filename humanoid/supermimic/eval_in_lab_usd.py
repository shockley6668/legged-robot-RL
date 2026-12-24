"""Closed-loop ONNX rollout & RTX video capture inside the scanned FSR213 lab USD (/home/dji/lab_scan/usd/lab.usd).

Supports both:
  - --mode ppo_full      : 68 -> 19 ONNX from humanoid_rl (humanoid_full_v1/v2/v3)
  - --mode supermimic_vel: 66 -> 19 ONNX from HybridRobotics/supermimic policy_velocity.onnx
"""

from __future__ import annotations

import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description="Walk SZTU_FSR213Humanoid_Full inside FSR213 lab.usd")
p.add_argument("--onnx", required=True)
p.add_argument("--mode", choices=["ppo_full", "supermimic_vel"], default="ppo_full")
p.add_argument("--lab-dir", default="/home/dji/lab_scan/usd")
p.add_argument("--repo-root", default=os.path.expanduser("~/bipedal_ws/legged-robot-RL"))
p.add_argument("--out-dir", default="/tmp/eval_lab_usd")
p.add_argument("--tag", default="lab_walk")
p.add_argument("--duration-s", type=float, default=14.0)
p.add_argument("--vx", type=float, default=0.40)
p.add_argument("--stand-s", type=float, default=2.0)
p.add_argument("--stop-s", type=float, default=2.0)
p.add_argument("--width", type=int, default=960)
p.add_argument("--height", type=int, default=540)
p.add_argument("--spawn-x", type=float, default=0.35)
p.add_argument("--spawn-y", type=float, default=2.15)
p.add_argument("--spawn-z", type=float, default=0.340)
p.add_argument("--yaw-deg", type=float, default=180.0)
p.add_argument("--upright", action="store_true", default=False)
p.add_argument("--action-scale-mode", choices=["flat", "beyondmimic"], default="flat")
p.add_argument("--gait-cycle", type=float, default=0.70)
p.add_argument("--clip-actions", type=float, default=2.0)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
args.rendering_mode = "balanced"
app = AppLauncher(args).app

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

sys.path.insert(0, args.repo_root)
sys.path.insert(0, args.lab_dir)
from humanoid_rl.humanoid_full_cfg import CONTROLLED_JOINTS, DEFAULT_JOINT_POS, HUMANOID_FULL_CFG, NECK_JOINTS
from make_skin import dress


def _t(x):
    if isinstance(x, torch.Tensor):
        return x
    if hasattr(x, "torch"):
        return torch.as_tensor(x.torch)
    return torch.as_tensor(x)


@configclass
class LabEvalCfg(InteractiveSceneCfg):
    lab = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Lab",
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(args.lab_dir, "lab.usd")),
    )
    robot = HUMANOID_FULL_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=HUMANOID_FULL_CFG.spawn.replace(usd_dir=f"/tmp/lab_eval_humanoid_usd_{os.getpid()}"),
    )
    cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/cam",
        update_period=0.0,
        height=args.height,
        width=args.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=16.0,
            horizontal_aperture=20.955,
            clipping_range=(0.05, 50.0),
        ),
    )


def main() -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    frames_dir = os.path.join(args.out_dir, f"{args.tag}_frames_25fps")
    os.makedirs(frames_dir, exist_ok=True)

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    in_dim = int(sess.get_inputs()[0].shape[1])
    hist_len = max(1, (in_dim - 3) // 63) if args.mode == "supermimic_vel" else 1
    hist = None
    print(f"[LAB] Loaded ONNX {args.onnx} | input={in_name}{sess.get_inputs()[0].shape} hist_len={hist_len}", flush=True)

    sim_cfg = sim_utils.SimulationCfg(
        dt=0.005,
        device=args.device,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="min",
            static_friction=1.0,
            dynamic_friction=0.9,
            restitution=0.0,
        ),
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    scene_cfg = LabEvalCfg(num_envs=1, env_spacing=20.0)
    # Spawn cleanly along wide obstacle-free main aisle
    yaw_rad = math.radians(args.yaw_deg)
    qw, qz = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)
    scene_cfg.robot.init_state.pos = (args.spawn_x, args.spawn_y, args.spawn_z)
    scene_cfg.robot.init_state.rot = (0.0, 0.0, qz, qw)
    scene_cfg.robot.spawn.articulation_props.solver_position_iteration_count = 8
    scene_cfg.robot.spawn.articulation_props.solver_velocity_iteration_count = 1
    scene = InteractiveScene(scene_cfg)

    stage = sim_utils.get_current_stage() if hasattr(sim_utils, "get_current_stage") else sim.stage
    nl = dress(stage, "/World/envs/env_0/Robot")
    from pxr import Usd, UsdPhysics, UsdShade, PhysxSchema
    mat_path = "/World/envs/env_0/RobotFootMat"
    mp = stage.DefinePrim(mat_path, "Material")
    pm = UsdPhysics.MaterialAPI.Apply(mp)
    pm.CreateStaticFrictionAttr(1.0)
    pm.CreateDynamicFrictionAttr(0.9)
    pm.CreateRestitutionAttr(0.0)
    mat = UsdShade.Material(mp)
    for pr in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot")):
        if pr.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(pr).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
            pc = PhysxSchema.PhysxCollisionAPI.Apply(pr)
            pc.CreateContactOffsetAttr(0.002)
            pc.CreateRestOffsetAttr(0.0)
    print(f"[LAB] Dressed {nl} robot links inside lab.usd", flush=True)

    sim.reset()
    robot = scene["robot"]
    cam = scene["cam"]
    jids, _ = robot.find_joints(CONTROLLED_JOINTS, preserve_order=True)
    nids, _ = robot.find_joints(NECK_JOINTS, preserve_order=True)
    if args.mode == "supermimic_vel":
        # Match mjlab SuperMimic rotor armature & joint friction in PhysX
        arm_vals = [0.005]*10 + [0.004] + [0.0032]*8
        robot.write_joint_armature_to_sim(torch.tensor([arm_vals], device=sim.device), joint_ids=jids)
        robot.write_joint_friction_coefficient_to_sim(torch.full((1, 19), 0.015, device=sim.device), joint_ids=jids)
        robot.write_joint_armature_to_sim(torch.full((1, len(nids)), 0.0005, device=sim.device), joint_ids=nids)
    if args.upright:
        upright_q = [
            0.0, 0.05, 0.31, -0.45, -0.14,
            0.0, -0.05, -0.31, 0.45, 0.14,
            0.0,
            0.0, 0.22, 0.0, 0.65,
            0.0, 0.22, 0.0, 0.65,
        ]
        default_q = torch.tensor(upright_q, device=sim.device, dtype=torch.float32)
    else:
        default_q = torch.tensor([DEFAULT_JOINT_POS[j] for j in CONTROLLED_JOINTS], device=sim.device, dtype=torch.float32)
    neck_zero = torch.zeros(1, len(nids), device=sim.device)
    last_act = np.zeros(19, dtype=np.float32)
    gait_phase = 0.0

    # Settle pose
    q_init = default_q.unsqueeze(0).clone()
    robot.write_joint_state_to_sim(q_init, torch.zeros_like(q_init), joint_ids=jids)
    robot.write_joint_state_to_sim(neck_zero, neck_zero, joint_ids=nids)
    robot.write_root_pose_to_sim(torch.tensor([[args.spawn_x, args.spawn_y, args.spawn_z, 0.0, 0.0, qz, qw]], device=sim.device))
    robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=sim.device))
    sim.forward()
    scene.update(0.0)

    step_dt = 0.02  # 50 Hz policy
    decim = 4
    total_steps = int(round(args.duration_s / step_dt))
    frame_idx = 0
    fell = False
    min_z = 9.0
    min_pgz = 9.0
    dist_log = []

    for s in range(total_steps):
        t = s * step_dt
        if t < args.stand_s or t >= args.duration_s - args.stop_s:
            cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        else:
            cmd = np.array([args.vx, 0.0, 0.0], dtype=np.float32)

        pos_w = _t(robot.data.root_pos_w)[0].cpu().numpy()
        av_b = _t(robot.data.root_ang_vel_b)[0].cpu().numpy().astype(np.float32)
        pg_b = _t(robot.data.projected_gravity_b)[0].cpu().numpy().astype(np.float32)
        jp = _t(robot.data.joint_pos)[0, jids].cpu().numpy().astype(np.float32)
        jv = _t(robot.data.joint_vel)[0, jids].cpu().numpy().astype(np.float32)
        dq_rel = jp - default_q.cpu().numpy()
        lv_b = _t(robot.data.root_lin_vel_b)[0].cpu().numpy().astype(np.float32)
        dist_log.append((t, float(pos_w[0]), float(pos_w[1]), float(pos_w[2]), float(lv_b[0]), float(av_b[2])))

        min_z = min(min_z, float(pos_w[2]))
        min_pgz = min(min_pgz, abs(float(pg_b[2])))
        if abs(float(pg_b[2])) < 0.75 or float(pos_w[2]) < 0.22:
            fell = True

        if args.mode == "ppo_full":
            is_mov = float(np.linalg.norm(cmd)) > 0.05
            if is_mov:
                gait_phase = (gait_phase + step_dt / args.gait_cycle) % 1.0
                clk = np.array([math.sin(2.0 * math.pi * gait_phase), math.cos(2.0 * math.pi * gait_phase)], dtype=np.float32)
            else:
                gait_phase = 0.0
                clk = np.array([0.0, 1.0], dtype=np.float32)
            cmd_s = np.array([cmd[0] * 2.0, cmd[1] * 2.0, cmd[2] * 0.25], dtype=np.float32)
            obs = np.concatenate([av_b * 0.25, pg_b, cmd_s, dq_rel, jv * 0.05, last_act, clk], axis=0)[None, :]
        else:
            # supermimic policy_velocity.onnx: term-major [pg*H, av*H, dq*H, jv*H, act*H, cmd(3)]
            ft = [pg_b, av_b, dq_rel, jv, last_act]
            if hist is None:
                hist = [[v.copy() for _ in range(hist_len)] for v in ft]
            else:
                for ti, v in enumerate(ft):
                    hist[ti] = hist[ti][1:] + [v.copy()]
            obs = np.concatenate([np.concatenate(h, axis=0) for h in hist] + [cmd], axis=0)[None, :]

        raw_act = sess.run(None, {in_name: obs.astype(np.float32)})[0][0]
        act = np.clip(raw_act, -args.clip_actions, args.clip_actions) if args.mode == "ppo_full" else raw_act
        last_act = act.astype(np.float32)
        sc_vec = torch.tensor([0.115,0.179,0.179,0.179,0.125, 0.115,0.179,0.179,0.179,0.125, 0.092, 0.097,0.097,0.097,0.125, 0.097,0.097,0.097,0.125], device=sim.device, dtype=torch.float32) if args.action_scale_mode == "beyondmimic" else 0.20
        tgt = default_q + sc_vec * torch.tensor(act, device=sim.device)
        robot.set_joint_position_target(tgt.unsqueeze(0), joint_ids=jids)
        robot.set_joint_position_target(neck_zero, joint_ids=nids)

        # Open 3/4 front-aisle tracking view matching heading
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -fy, fx
        eye = torch.tensor([[float(pos_w[0]) + fx * 1.45 - rx * 0.25, float(pos_w[1]) + fy * 1.45 - ry * 0.25, 0.72]], device=sim.device)
        look = torch.tensor([[float(pos_w[0]), float(pos_w[1]), 0.36]], device=sim.device)
        cam.set_world_poses_from_view(eye, look)

        render_now = (s % 2 == 0)  # 25 fps exactly (50 Hz / 2)
        for sub in range(decim):
            scene.write_data_to_sim()
            sim.step(render=render_now and (sub == decim - 1))
            scene.update(0.005)

        if render_now:
            rgb = _t(cam.data.output["rgb"])[0].cpu().numpy()[..., :3].astype(np.uint8)
            Image.fromarray(rgb).save(os.path.join(frames_dir, f"{frame_idx:04d}.png"))
            frame_idx += 1

    arr = np.array(dist_log)
    dx = float(arr[0, 1] - arr[-1, 1])  # facing -X so positive forward = -Δx
    dy = float(arr[-1, 2] - arr[0, 2])
    walk_mask = (arr[:, 0] >= args.stand_s + 0.5) & (arr[:, 0] < args.duration_s - args.stop_s)
    mean_vx = float(arr[walk_mask, 4].mean()) if walk_mask.any() else 0.0
    print(f"[LAB DONE] tag={args.tag} fell={fell} min_z={min_z:.3f}m min_pgz={min_pgz:.3f} dx_fwd={dx:+.3f}m dy={dy:+.3f}m mean_vx={mean_vx:+.3f}m/s frames={frame_idx}", flush=True)
    np.save(os.path.join(args.out_dir, f"{args.tag}_log.npy"), arr)


if __name__ == "__main__":
    main()
    app.close()

"""MuJoCo 1.0x full-color CAD evaluator & renderer for official SuperMimic policy_velocity.onnx (66 -> 19)."""

from __future__ import annotations

import argparse
import os
import re

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnxruntime as ort

CTRL_JOINTS = [
    "J_L0", "J_L1", "J_L2", "J_L3", "J_L4_ankle",
    "J_R0", "J_R1", "J_R2", "J_R3", "J_R4_ankle",
    "J_waist_yaw",
    "J_L_shoulder_pitch", "J_L_shoulder_roll", "J_L_shoulder_yaw", "J_L_elbow",
    "J_R_shoulder_pitch", "J_R_shoulder_roll", "J_R_shoulder_yaw", "J_R_elbow",
]
DEFAULT_Q = np.array([
    0.0, 0.05, 0.31, -0.45, -0.14,
    0.0, -0.05, -0.31, 0.45, 0.14,
    0.0,
    0.0, 0.22, 0.0, 0.65,
    0.0, 0.22, 0.0, 0.65,
], dtype=np.float32)
KP = np.array([24, 28, 28, 28, 22, 24, 28, 28, 28, 22, 30, 18, 18, 18, 14, 18, 18, 18, 14], dtype=np.float32)
KD = np.array([1.1, 2.1, 2.1, 2.1, 1.1, 1.1, 2.1, 2.1, 2.1, 1.1, 1.8, 0.7, 0.7, 0.7, 0.5, 0.7, 0.7, 0.7, 0.5], dtype=np.float32)
EFF = np.array([11, 20, 20, 20, 11, 11, 20, 20, 20, 11, 11, 7, 7, 7, 7, 7, 7, 7, 7], dtype=np.float32)
DT, DECIMATION, ACTION_SCALE = 0.02, 4, 0.20  # 200 Hz sim (0.005 s) matching mjlab


def quat_rot_inv(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, u = q_wxyz[0], q_wxyz[1:4]
    t = 2.0 * np.cross(u, v)
    return v - w * t + np.cross(u, t)


def foot_fz(model, data, l_id, r_id):
    fl, fr = 0.0, 0.0
    cf = np.zeros(6, dtype=np.float64)
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if b1 == l_id or b2 == l_id:
            mujoco.mj_contactForce(model, data, i, cf)
            fl += abs(float(cf[0]))
        elif b1 == r_id or b2 == r_id:
            mujoco.mj_contactForce(model, data, i, cf)
            fr += abs(float(cf[0]))
    return fl, fr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--mjcf", default=os.path.expanduser("~/bipedal_ws/supermimic_sztu/xmls/humanoid_supermimic.xml"))
    p.add_argument("--tag", default="supermimic_v1")
    p.add_argument("--out-dir", default="/tmp/eval_sm_mj")
    p.add_argument("--action-scale-mode", choices=["flat", "beyondmimic"], default="flat")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    frames_dir = os.path.join(args.out_dir, f"{args.tag}_frames_25fps")
    os.makedirs(frames_dir, exist_ok=True)

    # Inject checkerboard floor texture (matches render_humanoid_mujoco_1x.py)
    xml_txt = open(args.mjcf, "r", encoding="utf-8").read()
    xml_txt = re.sub(r'<geom[^>]*type="plane"[^>]*/>', "", xml_txt)
    xml_txt = re.sub(r'<light[^>]*/>', "", xml_txt)
    xml_txt = re.sub(r'<headlight[^>]*/>', '<headlight ambient="0.32 0.32 0.32" diffuse="0.28 0.28 0.28" specular="0.05 0.05 0.05"/>', xml_txt)
    xml_txt = xml_txt.replace(
        "<asset>",
        '<asset>\n    <texture name="chk_tex" type="2d" builtin="checker" rgb1="0.82 0.85 0.88" rgb2="0.68 0.72 0.76" width="512" height="512"/>\n    <material name="chk_mat" texture="chk_tex" texrepeat="16 16" texuniform="true" reflectance="0.03" shininess="0.1"/>',
    )
    xml_txt = xml_txt.replace(
        "<worldbody>",
        '<worldbody>\n    <light directional="true" pos="2 -3 6" dir="-0.35 0.50 -1" diffuse="0.45 0.45 0.45" specular="0.08 0.08 0.08" castshadow="true"/>\n    <geom name="floor" type="plane" size="20 20 0.1" material="chk_mat" contype="1" conaffinity="1" condim="3" friction="0.9 0.005 0.0001"/>',
    )
    # Hide orange collision alpha overlay for CAD-clean render
    xml_txt = xml_txt.replace('rgba="0.95 0.45 0.12 0.25"', 'rgba="0 0 0 0"')
    tmp_xml = os.path.join(args.out_dir, f"_tmp_{os.getpid()}.xml")
    open(tmp_xml, "w", encoding="utf-8").write(xml_txt)

    model = mujoco.MjModel.from_xml_path(tmp_xml)
    model.opt.timestep = 0.005
    data = mujoco.MjData(model)
    l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L4_Link_ankle")
    r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "R4_Link_ankle")
    l_sp_idx = CTRL_JOINTS.index("J_L_shoulder_pitch")
    r_sp_idx = CTRL_JOINTS.index("J_R_shoulder_pitch")

    act_scale_vec = np.array([0.115,0.179,0.179,0.179,0.125, 0.115,0.179,0.179,0.179,0.125, 0.092, 0.097,0.097,0.097,0.125, 0.097,0.097,0.097,0.125], dtype=np.float32) if args.action_scale_mode == "beyondmimic" else np.full(19, ACTION_SCALE, dtype=np.float32)
    print(f"[SM MJ] action_scale_mode={args.action_scale_mode} ankle={act_scale_vec[4]:.3f} waist={act_scale_vec[10]:.3f}")
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    in_dim = int(sess.get_inputs()[0].shape[1])
    hist_len = max(1, (in_dim - 3) // 63)
    print(f"[SM MJ] in_dim={in_dim} -> auto hist_len={hist_len}", flush=True)
    # Per-term histories (term-major layout: [pg_t0..tH-1, av_t0..tH-1, dq_t0..tH-1, jv_t0..tH-1, act_t0..tH-1, cmd])
    hist = None

    data.qpos[0:3] = [0.0, 0.0, 0.340]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:] = DEFAULT_Q
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.azimuth = 132.0
    cam.elevation = -16.0
    cam.distance = 1.65

    schedule = [
        ("STAND",     0.0,  2.5,  (0.0,  0.0,  0.0)),
        ("FWD_0.4",   2.5,  6.5,  (0.4,  0.0,  0.0)),
        ("FWD_0.55",  6.5,  9.5,  (0.55, 0.0,  0.0)),
        ("YAW_0.5",   9.5, 12.0,  (0.0,  0.0,  0.5)),
        ("LEFT_0.25",12.0, 14.5,  (0.0,  0.25, 0.0)),
        ("BACK_-0.3",14.5, 17.5,  (-0.3, 0.0,  0.0)),
        ("STOP",     17.5, 20.0,  (0.0,  0.0,  0.0)),
    ]

    last_act = np.zeros(19, dtype=np.float32)
    logs = []
    gif_frames = []
    kf_imgs = []
    kf_times = np.linspace(0.0, 19.90, 8)
    kf_next = 0
    fidx = 0
    fell = False

    n_steps = int(round(20.0 / DT))
    for s in range(n_steps):
        t = s * DT
        cmd = (0.0, 0.0, 0.0)
        seg = "STAND"
        for nm, t0, t1, c in schedule:
            if t0 <= t < t1:
                seg, cmd = nm, c
                break

        q_wxyz = data.qpos[3:7].astype(np.float32)
        pg_b = quat_rot_inv(q_wxyz, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        av_b = data.qvel[3:6].astype(np.float32)
        lv_b = quat_rot_inv(q_wxyz, data.qvel[0:3].astype(np.float32))
        qj = data.qpos[7:].astype(np.float32)
        vj = data.qvel[6:].astype(np.float32)

        frame_terms = [pg_b, av_b, qj - DEFAULT_Q, vj, last_act]
        if hist is None:
            hist = [[t.copy() for _ in range(hist_len)] for t in frame_terms]
        else:
            for ti, val in enumerate(frame_terms):
                hist[ti] = hist[ti][1:] + [val.copy()]
        obs = np.concatenate([np.concatenate(h, axis=0) for h in hist] + [np.array(cmd, dtype=np.float32)], axis=0)[None, :]
        act = sess.run(None, {in_name: obs.astype(np.float32)})[0][0].astype(np.float32)
        last_act = act
        q_tgt = DEFAULT_Q + act_scale_vec * act

        last_tau = np.zeros(19, dtype=np.float32)
        for _ in range(DECIMATION):
            tau = np.clip(KP * (q_tgt - data.qpos[7:]) - KD * data.qvel[6:], -EFF, EFF)
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[6:] = tau
            mujoco.mj_step(model, data)
            last_tau = tau.astype(np.float32)

        fl, fr = foot_fz(model, data, l_id, r_id)
        if abs(float(pg_b[2])) < 0.45 or float(data.qpos[2]) < 0.16:
            fell = True
        logs.append((t, seg, float(lv_b[0]), float(lv_b[1]), float(av_b[2]), fl, fr,
                     float(max(abs(last_tau[3]), abs(last_tau[8]))),
                     float(max(abs(last_tau[4]), abs(last_tau[9]))),
                     float(np.degrees(data.qpos[7 + l_sp_idx])),
                     float(np.degrees(data.qpos[7 + r_sp_idx])),
                     float(data.qpos[2])))

        if s % 2 == 0:
            cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), 0.36]
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            imageio.imwrite(os.path.join(frames_dir, f"{fidx:04d}.png"), rgb)
            if fidx % 2 == 0:  # ~12.5fps -> skip for 10fps gif
                gif_frames.append(rgb[::2, ::2])
            if kf_next < len(kf_times) and t >= kf_times[kf_next] - 0.01:
                kf_imgs.append((t, rgb.copy()))
                kf_next += 1
            fidx += 1

    os.remove(tmp_xml)
    imageio.mimsave(os.path.join(args.out_dir, f"{args.tag}_mj_1x_10fps.gif"), gif_frames[::1], fps=12.5, loop=0)

    # Keyframes grid
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))
    for ax, (kt, im) in zip(axes.flat, kf_imgs):
        ax.imshow(im)
        ax.set_title(f"t={kt:.1f}s", fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"{args.tag}_mj_keyframes.png"), dpi=140)
    plt.close(fig)

    # Waveforms
    ts = np.array([x[0] for x in logs])
    vx = np.array([x[2] for x in logs])
    vy = np.array([x[3] for x in logs])
    wz = np.array([x[4] for x in logs])
    fl = np.array([x[5] for x in logs])
    fr = np.array([x[6] for x in logs])
    ktau = np.array([x[7] for x in logs])
    atau = np.array([x[8] for x in logs])
    la = np.array([x[9] for x in logs])
    ra = np.array([x[10] for x in logs])

    fig, axs = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    axs[0].plot(ts, vx, label="vx"); axs[0].plot(ts, vy, label="vy"); axs[0].plot(ts, wz, label="wz")
    axs[0].set_ylabel("Vel"); axs[0].legend(ncol=3); axs[0].grid(alpha=0.3)
    axs[0].set_title(f"{args.tag} (SuperMimic Official, 15.17 kg, 1.0x MuJoCo) | fell={fell}")
    axs[1].plot(ts, fl, label="L Fz"); axs[1].plot(ts, fr, label="R Fz"); axs[1].axhline(190, color="r", ls=":")
    axs[1].set_ylabel("Fz [N]"); axs[1].legend(ncol=2); axs[1].grid(alpha=0.3)
    axs[2].plot(ts, ktau, label="max|knee tau|"); axs[2].plot(ts, atau, label="max|ankle tau|")
    axs[2].axhline(8.0, color="r", ls=":", label="J8006 rated 8Nm")
    axs[2].set_ylabel("Torque [Nm]"); axs[2].legend(ncol=3); axs[2].grid(alpha=0.3)
    axs[3].plot(ts, la, label="L shoulder_pitch [deg]"); axs[3].plot(ts, ra, label="R shoulder_pitch [deg]")
    axs[3].set_ylabel("Arm [deg]"); axs[3].set_xlabel("Time [s]"); axs[3].legend(ncol=2); axs[3].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"{args.tag}_mj_waveforms.png"), dpi=140)
    plt.close(fig)

    print(f"[SUPERMIMIC MJ 1.0x] fell={fell} | mass={float(model.body_mass.sum()):.2f}kg | arm_swing_span=L[{la.min():.1f},{la.max():.1f}]deg")
    for nm, t0, t1, _ in schedule:
        m = (ts >= t0 + 0.5) & (ts < t1)
        extra = f" | anklePk={atau[m].max():.2f}Nm"
        if nm == "FWD_0.4":
            m_ss = (ts >= t0 + 1.0) & (ts < t1)
            idx_lo = np.where((ts >= t0) & (ts < t1) & (np.abs(fl - fr) > 60.0))[0]
            lat = (ts[idx_lo[0]] - t0) if len(idx_lo) else -1.0
            extra += f" | ss_vx={vx[m_ss].mean():+.3f} | takeoff={lat:.2f}s"
        print(f"  {nm:10s} vx={vx[m].mean():+.3f} vy={vy[m].mean():+.3f} wz={wz[m].mean():+.3f} | FzPk={max(fl[m].max(), fr[m].max()):.1f}N | kneeRMS={np.sqrt(np.mean(ktau[m]**2)):.2f}Nm{extra}")
    print(f"[SAVED] {args.out_dir}/{args.tag}_mj_1x_10fps.gif | {fidx} PNGs in {frames_dir}")


if __name__ == "__main__":
    main()

"""Build harmonized SuperMimic v5 motion bank (motions_v5_clean):
- Fixes v4 2.0s STAND->FWD_0.4 hesitation: shorter bio lead/tail (0.2s) + 2x fwd_0.40 + 4 brisk s2w clips
- Fixes v4 crouch clash: uses clip p10 stance dz as g1_dz_nom -> LAFAN1 matches bio upright knee (-0.54..-0.60)
- Fixes v4 281-325N Fz / 9.5Nm ankle heel-strike spikes: 0.80x calmer LAFAN1 cadence + near-flat TPU sole (±0.025 rad)
- Drops out-of-range lafan_w1s5_a (wz=-0.85 rad/s), keeps 6 clean LAFAN1 windows + exact L<->R mirrors
"""

from __future__ import annotations

import glob
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

import retarget_lafan1_to_sztu as rl


def extract_g1_window_v5(
    mg: mujoco.MjModel,
    dg: mujoco.MjData,
    ms: mujoco.MjModel,
    ds: mujoco.MjData,
    arr: np.ndarray,
    start: int,
    length: int,
    fps_out: float = 50.0,
    time_scale: float = 0.80,
) -> dict[str, np.ndarray]:
    sub = arr[start : start + length].copy()
    fps_in = 30.0
    n_in = len(sub)
    ids = {
        "lh": mujoco.mj_name2id(mg, mujoco.mjtObj.mjOBJ_BODY, "left_hip_pitch_link"),
        "rh": mujoco.mj_name2id(mg, mujoco.mjtObj.mjOBJ_BODY, "right_hip_pitch_link"),
        "la": mujoco.mj_name2id(mg, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"),
        "ra": mujoco.mj_name2id(mg, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"),
    }
    ls = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    rs = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_SITE, "right_foot")

    # Pre-pass: measure clip stance dz (10th percentile = lowest/most-extended foot) so upright knee matches bio_*
    dz_samples = []
    for k in range(n_in):
        row = sub[k]
        qwxyz = np.array([row[6], row[3], row[4], row[5]], dtype=np.float64)
        qwxyz /= np.linalg.norm(qwxyz)
        dg.qpos[0:3] = row[0:3]
        dg.qpos[3:7] = qwxyz
        dg.qpos[7 : 7 + 29] = row[7 : 7 + 29]
        mujoco.mj_forward(mg, dg)
        l_rel = rl.quat_rot_inv(qwxyz, dg.xpos[ids["la"]] - dg.xpos[ids["lh"]])
        r_rel = rl.quat_rot_inv(qwxyz, dg.xpos[ids["ra"]] - dg.xpos[ids["rh"]])
        dz_samples.extend([float(l_rel[2]), float(r_rel[2])])
    g1_dz_nom = float(np.percentile(dz_samples, 10))
    g1_dy_l, g1_dy_r = 0.0540, -0.0540

    lo = np.array([ms.jnt_range[i + 1, 0] for i in range(19)], dtype=np.float64)
    hi = np.array([ms.jnt_range[i + 1, 1] for i in range(19)], dtype=np.float64)
    mid = 0.5 * (lo + hi)
    half = 0.45 * (hi - lo)
    lo_s, hi_s = mid - half, mid + half

    root_xy_in = np.zeros((n_in, 2), dtype=np.float64)
    root_rpy_in = np.zeros((n_in, 3), dtype=np.float64)
    q_in = np.zeros((n_in, 19), dtype=np.float64)

    x0, y0 = float(sub[0, 0]), float(sub[0, 1])
    _, _, yaw0 = rl.quat_to_rpy(np.array([sub[0, 6], sub[0, 3], sub[0, 4], sub[0, 5]]))
    c0, s0 = math.cos(-yaw0), math.sin(-yaw0)

    for k in range(n_in):
        row = sub[k]
        qwxyz = np.array([row[6], row[3], row[4], row[5]], dtype=np.float64)
        qwxyz /= np.linalg.norm(qwxyz)
        roll, pitch, yaw = rl.quat_to_rpy(qwxyz)

        dg.qpos[0:3] = row[0:3]
        dg.qpos[3:7] = qwxyz
        dg.qpos[7 : 7 + 29] = row[7 : 7 + 29]
        mujoco.mj_forward(mg, dg)

        dx_w = (float(row[0]) - x0) * rl.LEG_SCALE
        dy_w = (float(row[1]) - y0) * rl.LEG_SCALE
        root_xy_in[k, 0] = c0 * dx_w - s0 * dy_w
        root_xy_in[k, 1] = s0 * dx_w + c0 * dy_w
        dyaw = math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))
        root_rpy_in[k] = [max(-0.06, min(0.06, roll * 0.35)), max(-0.06, min(0.06, pitch * 0.35)), dyaw]

        l_rel = rl.quat_rot_inv(qwxyz, dg.xpos[ids["la"]] - dg.xpos[ids["lh"]])
        r_rel = rl.quat_rot_inv(qwxyz, dg.xpos[ids["ra"]] - dg.xpos[ids["rh"]])
        l_mat = dg.xmat[ids["la"]].reshape(3, 3)
        r_mat = dg.xmat[ids["ra"]].reshape(3, 3)
        l_fwd_b = rl.quat_rot_inv(qwxyz, l_mat[:, 0])
        r_fwd_b = rl.quat_rot_inv(qwxyz, r_mat[:, 0])
        l_fp = math.atan2(float(l_fwd_b[2]), math.hypot(float(l_fwd_b[0]), float(l_fwd_b[1])))
        r_fp = math.atan2(float(r_fwd_b[2]), math.hypot(float(r_fwd_b[0]), float(r_fwd_b[1])))

        q = rl.DEFAULT_Q.copy()
        j = row[7 : 7 + 29]
        q[0] = max(-0.30, min(0.30, float(j[2])))
        q[5] = max(-0.30, min(0.30, float(j[8])))

        ly_delta = (float(l_rel[1]) - g1_dy_l) * rl.LEG_SCALE
        ry_delta = (float(r_rel[1]) - g1_dy_r) * rl.LEG_SCALE
        q[1] = max(-0.03, min(0.16, 0.05 - math.atan2(ly_delta, 0.275) * 0.55))
        q[6] = max(-0.16, min(0.03, -0.05 - math.atan2(ry_delta, 0.275) * 0.55))

        # Upright hip height matched to bio_* (stance knee ~ -0.52 rad, gentler swing clearance)
        z_base = rl.Z_NOM_UPRIGHT + 0.004  # ~ -0.272 m -> knee ~ -0.52 rad
        lx_s = float(l_rel[0]) * rl.LEG_SCALE * 0.90 + rl.STANCE_X_TRIM
        lz_s = z_base + max(-0.005, (float(l_rel[2]) - g1_dz_nom) * rl.LEG_SCALE * 0.85)
        rx_s = float(r_rel[0]) * rl.LEG_SCALE * 0.90 + rl.STANCE_X_TRIM
        rz_s = z_base + max(-0.005, (float(r_rel[2]) - g1_dz_nom) * rl.LEG_SCALE * 0.85)
        q_l2, q_l3, q_l4 = rl.solve_digitigrade_ik(lx_s, lz_s)
        q_r2m, q_r3m, q_r4m = rl.solve_digitigrade_ik(rx_s, rz_s)

        # Near-flat TPU sole landing (max ±0.025 rad vs v4 ±0.12 rad!) -> eliminates edge-slap Fz/ankle spikes!
        l_toe_up = max(-0.025, min(0.025, 0.06 * l_fp))
        r_toe_up = max(-0.025, min(0.025, 0.06 * r_fp))
        q[2], q[3], q[4] = q_l2, q_l3, q_l4 + l_toe_up
        q[7], q[8], q[9] = -q_r2m, -q_r3m, -(q_r4m + r_toe_up)

        q[10] = max(-0.40, min(0.40, float(j[12]) * 1.05))
        q[11] = max(-0.60, min(0.70, -float(j[15]) * 0.78))
        q[12] = max(0.16, min(0.50, float(j[16]) * 0.60 + 0.08))
        q[13] = max(-0.40, min(0.40, float(j[17]) * 0.40))
        q[14] = max(0.38, min(1.20, 0.52 + max(0.0, float(j[18])) * 0.50))
        q[15] = max(-0.60, min(0.70, -float(j[22]) * 0.78))
        q[16] = max(0.16, min(0.50, -float(j[23]) * 0.60 + 0.08))
        q[17] = max(-0.40, min(0.40, -float(j[24]) * 0.40))
        q[18] = max(0.38, min(1.20, 0.52 + max(0.0, float(j[25])) * 0.50))
        q_in[k] = np.clip(q, lo_s, hi_s)

    root_rpy_in[:, 2] = np.unwrap(root_rpy_in[:, 2])
    # Time-stretch by 1/time_scale (0.80x calmer cadence -> softer landing impulse!)
    t_in = np.arange(n_in, dtype=np.float64) / (fps_in * time_scale)
    dur = t_in[-1]
    n_out = int(round(dur * fps_out)) + 1
    t_out = np.linspace(0.0, dur, n_out)

    root_xy = np.column_stack([np.interp(t_out, t_in, root_xy_in[:, c]) for c in range(2)])
    root_rpy = np.column_stack([np.interp(t_out, t_in, root_rpy_in[:, c]) for c in range(3)])
    q_out = np.column_stack([np.interp(t_out, t_in, q_in[:, c]) for c in range(19)])

    root_xy = gaussian_filter1d(root_xy, sigma=1.4, axis=0)
    root_rpy = gaussian_filter1d(root_rpy, sigma=1.4, axis=0)
    q_out = gaussian_filter1d(q_out, sigma=1.4, axis=0)
    q_out = np.clip(q_out, lo_s, hi_s)

    root_pos = np.zeros((n_out, 3), dtype=np.float64)
    root_quat = np.zeros((n_out, 4), dtype=np.float64)
    for k in range(n_out):
        quat = rl.rpy_to_quat(root_rpy[k, 0], root_rpy[k, 1], root_rpy[k, 2])
        ds.qpos[0:2] = root_xy[k]
        ds.qpos[2] = 0.40
        ds.qpos[3:7] = quat
        ds.qpos[7:] = q_out[k]
        mujoco.mj_forward(ms, ds)
        min_z = min(float(ds.site_xpos[ls, 2]), float(ds.site_xpos[rs, 2]))
        root_pos[k] = [root_xy[k, 0], root_xy[k, 1], 0.40 - min_z]
        root_quat[k] = quat

    dt = 1.0 / fps_out
    root_lin_vel = np.gradient(root_pos, dt, axis=0)
    joint_vel = np.gradient(q_out, dt, axis=0)
    d_rpy = np.gradient(root_rpy, dt, axis=0)
    root_ang_vel = np.zeros((n_out, 3), dtype=np.float64)
    for k in range(n_out):
        _, _, y = root_rpy[k]
        cy, sy = math.cos(y), math.sin(y)
        root_ang_vel[k, 0] = cy * d_rpy[k, 0] - sy * d_rpy[k, 1]
        root_ang_vel[k, 1] = sy * d_rpy[k, 0] + cy * d_rpy[k, 1]
        root_ang_vel[k, 2] = d_rpy[k, 2]

    return {
        "fps": np.array(fps_out, dtype=np.float32),
        "joint_names": np.array(rl.CTRL_JOINTS),
        "root_pos_w": root_pos.astype(np.float32),
        "root_quat_w": root_quat.astype(np.float32),
        "root_lin_vel_w": root_lin_vel.astype(np.float32),
        "root_ang_vel_w": root_ang_vel.astype(np.float32),
        "joint_pos": q_out.astype(np.float32),
        "joint_vel": joint_vel.astype(np.float32),
    }


def make_biomech_clip_v5(
    ms: mujoco.MjModel,
    ds: mujoco.MjData,
    vx: float,
    vy: float,
    wz: float,
    duration_s: float = 5.6,
    fps: float = 50.0,
    phase_offset: float = 0.0,
    lead: float = 0.20,
    tail: float = 0.20,
    ramp_s: float = 0.20,
) -> dict[str, np.ndarray]:
    ls = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    rs = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
    n = int(round(duration_s * fps))
    dt = 1.0 / fps
    moving = math.hypot(vx, vy) + abs(wz) > 0.03
    cycle_s = 0.84
    stance_frac = 0.61
    swing_frac = 1.0 - stance_frac

    half_st = 0.5 * cycle_s * stance_frac
    x_amp = max(-0.095, min(0.095, vx * half_st))
    roll_amp = max(-0.18, min(0.18, vy * half_st * 3.0))
    yaw_amp = max(-0.22, min(0.22, wz * half_st))
    lift_m = 0.033

    lo = np.array([ms.jnt_range[i + 1, 0] for i in range(19)], dtype=np.float64)
    hi = np.array([ms.jnt_range[i + 1, 1] for i in range(19)], dtype=np.float64)
    mid = 0.5 * (lo + hi)
    half = 0.45 * (hi - lo)
    lo_s, hi_s = mid - half, mid + half

    root_pos = np.zeros((n, 3), dtype=np.float64)
    root_quat = np.zeros((n, 4), dtype=np.float64)
    q_out = np.zeros((n, 19), dtype=np.float64)

    x_w, y_w, yaw_w = 0.0, 0.0, 0.0
    ld, tl = (lead, tail) if moving else (0.0, 0.0)
    for k in range(n):
        t = k * dt
        ramp = 1.0
        if moving:
            if t < ld or t > duration_s - tl:
                ramp = 0.0
            else:
                ramp = max(0.0, min(1.0, (t - ld) / ramp_s, (duration_s - tl - t) / ramp_s))
        vx_t, vy_t, wz_t = vx * ramp, vy * ramp, wz * ramp
        if k > 0:
            cy, sy = math.cos(yaw_w), math.sin(yaw_w)
            x_w += (cy * vx_t - sy * vy_t) * dt
            y_w += (sy * vx_t + cy * vy_t) * dt
            yaw_w += wz_t * dt

        q = rl.DEFAULT_Q.copy()
        if moving and ramp > 0.02:
            phi_l = ((t - ld) / cycle_s + phase_offset) % 1.0
            phi_r = (phi_l + 0.5) % 1.0

            def leg_sig(phi: float) -> tuple[float, float]:
                if phi < stance_frac:
                    s = phi / stance_frac
                    return 1.0 - 2.0 * s, rl.Z_NOM_UPRIGHT
                s = (phi - stance_frac) / swing_frac
                u = s - math.sin(2.0 * math.pi * s) / (2.0 * math.pi)
                return -1.0 + 2.0 * u, rl.Z_NOM_UPRIGHT + lift_m * ramp * (0.5 - 0.5 * math.cos(2.0 * math.pi * s))

            sl, zl = leg_sig(phi_l)
            sr, zr = leg_sig(phi_r)
            bob = 0.004 * ramp * math.cos(4.0 * math.pi * phi_l)
            sway = 0.022 * ramp * math.sin(2.0 * math.pi * phi_l)  # tighter lateral sway than v4 0.032!

            q[0] = yaw_amp * ramp * sl * 0.5
            q[5] = yaw_amp * ramp * sr * 0.5
            q[1] = 0.05 + sway - roll_amp * ramp * sl * 0.5
            q[6] = -0.05 + sway - roll_amp * ramp * sr * 0.5
            ql2, ql3, ql4 = rl.solve_digitigrade_ik(x_amp * ramp * sl + rl.STANCE_X_TRIM, zl - bob)
            qr2m, qr3m, qr4m = rl.solve_digitigrade_ik(x_amp * ramp * sr + rl.STANCE_X_TRIM, zr - bob)
            q[2], q[3], q[4] = ql2, ql3, ql4
            q[7], q[8], q[9] = -qr2m, -qr3m, -qr4m

            vx_frac = max(-0.7, min(1.0, vx_t / 0.45))
            arm_sw = 0.24 * vx_frac * (-math.cos(2.0 * math.pi * phi_l))
            q[10] = -0.06 * vx_frac * math.cos(2.0 * math.pi * phi_l)
            q[11] = rl.DEFAULT_Q[11] + arm_sw
            q[15] = rl.DEFAULT_Q[15] - arm_sw
            q[14] = rl.DEFAULT_Q[14] + 0.10 * max(0.0, arm_sw / 0.24)
            q[18] = rl.DEFAULT_Q[18] + 0.10 * max(0.0, -arm_sw / 0.24)

        q = np.clip(q, lo_s, hi_s)
        quat = rl.rpy_to_quat(0.0, 0.0, yaw_w)
        ds.qpos[0:3] = [x_w, y_w, 0.40]
        ds.qpos[3:7] = quat
        ds.qpos[7:] = q
        mujoco.mj_forward(ms, ds)
        min_z = min(float(ds.site_xpos[ls, 2]), float(ds.site_xpos[rs, 2]))
        root_pos[k] = [x_w, y_w, 0.40 - min_z]
        root_quat[k] = quat
        q_out[k] = q

    root_lin_vel = np.gradient(root_pos, dt, axis=0)
    joint_vel = np.gradient(q_out, dt, axis=0)
    yaw_u = np.unwrap(2.0 * np.arctan2(root_quat[:, 3], root_quat[:, 0]))
    root_ang_vel = np.zeros((n, 3), dtype=np.float64)
    root_ang_vel[:, 2] = np.gradient(yaw_u, dt)

    return {
        "fps": np.array(fps, dtype=np.float32),
        "joint_names": np.array(rl.CTRL_JOINTS),
        "root_pos_w": root_pos.astype(np.float32),
        "root_quat_w": root_quat.astype(np.float32),
        "root_lin_vel_w": root_lin_vel.astype(np.float32),
        "root_ang_vel_w": root_ang_vel.astype(np.float32),
        "joint_pos": q_out.astype(np.float32),
        "joint_vel": joint_vel.astype(np.float32),
    }


def main() -> None:
    raw_dir = os.path.expanduser("~/bipedal_ws/supermimic_sztu/lafan1_raw")
    out_dir = os.path.expanduser("~/bipedal_ws/supermimic_sztu/motions_v5_clean")
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "*.npz")):
        os.remove(old)

    mg = mujoco.MjModel.from_xml_path(os.path.expanduser("~/bipedal_ws/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"))
    dg = mujoco.MjData(mg)
    ms = mujoco.MjModel.from_xml_path(os.path.expanduser("~/bipedal_ws/supermimic_sztu/xmls/humanoid_supermimic.xml"))
    ds = mujoco.MjData(ms)

    # Dropped lafan_w1s5_a (wz=-0.85 out of range!); added lafan_w3s1_a (calm turning walk)
    windows = [
        ("lafan_w1s1_a", "walk1_subject1.csv", 600, 160),
        ("lafan_w1s1_b", "walk1_subject1.csv", 2400, 160),
        ("lafan_w1s1_c", "walk1_subject1.csv", 4800, 160),
        ("lafan_w1s1_d", "walk1_subject1.csv", 6000, 160),
        ("lafan_w2s1_a", "walk2_subject1.csv", 600, 160),
        ("lafan_w3s1_a", "walk3_subject1.csv", 1200, 160),
    ]

    cache: dict[str, np.ndarray] = {}
    total_frames = 0
    preview_clip = None

    for name, fn, st, ln in windows:
        if fn not in cache:
            cache[fn] = np.loadtxt(os.path.join(raw_dir, fn), delimiter=",")
        arr = cache[fn]
        if st + ln > len(arr) or arr[st : st + ln, 2].min() < 0.68:
            print(f"  [SKIP] {name}: low z={arr[st:st+ln,2].min():.3f}")
            continue
        clip = extract_g1_window_v5(mg, dg, ms, ds, arr, st, ln, time_scale=0.80)
        mclip = rl.mirror_clip_lr(clip)
        assert all(np.isfinite(v).all() for k, v in clip.items() if k != "joint_names")
        assert all(np.isfinite(v).all() for k, v in mclip.items() if k != "joint_names")
        np.savez(os.path.join(out_dir, f"{name}.npz"), **clip)
        np.savez(os.path.join(out_dir, f"{name}_mir.npz"), **mclip)
        total_frames += len(clip["joint_pos"]) * 2
        v = clip["root_lin_vel_w"]; rq = clip["root_quat_w"]
        vw, vx, vy, vz = rq[:,0], -rq[:,1], -rq[:,2], -rq[:,3]
        xyz = np.stack([vx,vy,vz],-1); uv = np.cross(xyz, v)
        vb = v + 2.0 * (vw[:,None]*uv + np.cross(xyz, uv))
        wz = clip["root_ang_vel_w"][:,2]
        kl_m = clip["joint_pos"][:,3].mean(); zm = clip["root_pos_w"][:,2].mean()
        print(f"  [LAFAN+MIR] {name:14s} T={len(v):3d}x2 vx={vb[:,0].mean():+.3f} wz={wz.mean():+.3f} kL={kl_m:+.2f} z={zm:.3f}")
        if preview_clip is None:
            preview_clip = clip

    ls = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    rs = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
    q_chk = preview_clip["joint_pos"][50]
    qm_chk = rl.mirror_clip_lr(preview_clip)["joint_pos"][50]
    ds.qpos[0:3] = [0, 0, 0.35]; ds.qpos[3:7] = [1, 0, 0, 0]; ds.qpos[7:] = q_chk; mujoco.mj_forward(ms, ds)
    lf0 = ds.site_xpos[ls].copy()
    ds.qpos[7:] = qm_chk; mujoco.mj_forward(ms, ds)
    rf1 = ds.site_xpos[rs].copy()
    sym_err = max(abs(lf0[0] - rf1[0]), abs(lf0[1] + rf1[1]), abs(lf0[2] - rf1[2]))
    print(f"  [MIRROR CHECK] max FK sym err = {sym_err*1000:.3f} mm")
    assert sym_err < 0.002

    # Crisp steady biomech clips (short lead/tail=0.20s, ramp=0.20s) + explicit brisk s2w transition clips!
    bio_specs = [
        ("bio_stand",        0.0,   0.0,   0.0,  5.0, 0.0, 0.00, 0.00, 0.10),
        ("bio_fwd_0p35",     0.35,  0.0,   0.0,  5.6, 0.0, 0.20, 0.20, 0.20),
        ("bio_fwd_0p40_a",   0.40,  0.0,   0.0,  5.6, 0.0, 0.20, 0.20, 0.20),
        ("bio_fwd_0p40_b",   0.40,  0.0,   0.0,  5.6, 0.5, 0.20, 0.20, 0.20),
        ("bio_fwd_0p55_a",   0.55,  0.0,   0.0,  5.6, 0.0, 0.20, 0.20, 0.20),
        ("bio_fwd_0p55_b",   0.55,  0.0,   0.0,  5.6, 0.5, 0.20, 0.20, 0.20),
        ("bio_back_0p30_a", -0.30,  0.0,   0.0,  5.6, 0.0, 0.20, 0.20, 0.20),
        ("bio_back_0p30_b", -0.30,  0.0,   0.0,  5.6, 0.5, 0.20, 0.20, 0.20),
        ("bio_strafe_l_a",   0.0,   0.25,  0.0,  5.6, 0.0, 0.20, 0.20, 0.20),
        ("bio_strafe_l_b",   0.0,   0.22,  0.0,  5.6, 0.5, 0.20, 0.20, 0.20),
        ("bio_strafe_r_a",   0.0,  -0.25,  0.0,  5.6, 0.0, 0.20, 0.20, 0.20),
        ("bio_strafe_r_b",   0.0,  -0.22,  0.0,  5.6, 0.5, 0.20, 0.20, 0.20),
        ("bio_turn_l",       0.0,   0.0,   0.50, 5.6, 0.0, 0.20, 0.20, 0.20),
        ("bio_turn_r",       0.0,   0.0,  -0.50, 5.6, 0.0, 0.20, 0.20, 0.20),
        ("bio_diag_fl",      0.30,  0.15,  0.0,  5.6, 0.0, 0.20, 0.20, 0.20),
        ("bio_diag_fr",      0.30, -0.15,  0.0,  5.6, 0.0, 0.20, 0.20, 0.20),
        # Explicit Stand -> Walk -> Stand transitions (0.35s stand, 0.18s brisk takeoff, 0.75s stop!)
        ("s2w_fwd_0p40_a",   0.40,  0.0,   0.0,  5.0, 0.0, 0.35, 0.75, 0.18),
        ("s2w_fwd_0p40_b",   0.40,  0.0,   0.0,  5.0, 0.5, 0.35, 0.75, 0.18),
        ("s2w_fwd_0p55",     0.55,  0.0,   0.0,  5.0, 0.0, 0.35, 0.75, 0.18),
        ("s2w_back_0p30",   -0.30,  0.0,   0.0,  5.0, 0.0, 0.35, 0.75, 0.18),
    ]
    for name, vx, vy, wz, dur, ph0, ld, tl, rp in bio_specs:
        clip = make_biomech_clip_v5(ms, ds, vx, vy, wz, dur, phase_offset=ph0, lead=ld, tail=tl, ramp_s=rp)
        np.savez(os.path.join(out_dir, f"{name}.npz"), **clip)
        total_frames += len(clip["joint_pos"])
        v = clip["root_lin_vel_w"]; rq = clip["root_quat_w"]
        vw, vx_, vy_, vz_ = rq[:,0], -rq[:,1], -rq[:,2], -rq[:,3]
        xyz = np.stack([vx_,vy_,vz_],-1); uv = np.cross(xyz, v)
        vb = v + 2.0 * (vw[:,None]*uv + np.cross(xyz, uv))
        kl_m = clip["joint_pos"][:,3].mean(); zm = clip["root_pos_w"][:,2].mean()
        print(f"  [BIO]   {name:16s} T={len(v):3d} vx={vb[:,0].mean():+.3f} vy={vb[:,1].mean():+.3f} kL={kl_m:+.2f} z={zm:.3f}")

    print(f"[OK] Total clips: {len(windows)*2 + len(bio_specs)} | Total frames: {total_frames} (<=15000: {total_frames <= 15000}) in {out_dir}")


if __name__ == "__main__":
    main()

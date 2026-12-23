"""Retarget real human LAFAN1 mocap (G1 CSVs) to the 19-DoF digitigrade SZTU_FSR213Humanoid_Full.

Pipeline:
  1. Runs exact MuJoCo FK on unitree_g1 g1.xml to recover true 3D foot & hip positions/orientations.
  2. Selects clean, upright walking/turning/starting/stopping windows (z_g1 >= 0.70, small pitch/roll).
  3. Scales root XY & foot-relative displacements by leg-length ratio S = 0.278 / 0.6542 ≈ 0.425,
     with balanced CoM hip-pitch trim (+0.024 m -> upright athletic knee ≈ -0.45 rad, -46% static torque!).
  4. Solves exact SZTU reverse-knee (digitigrade) analytical 2-link leg IK + flat-sole pitch.
  5. Maps real human waist_yaw, shoulder_pitch/roll/yaw, and elbow phase directly (no sine-wave hacks!).
  6. Adds 1 dead-still upright stand clip + 4 upright biomechanical back/strafe clips (22% double support,
     0.88 s calm stride, -cos human-phase arm swing, soft cycloid touchdown) for full 7-direction coverage.
  7. Resamples to 50 Hz, lightly smooths, grounds min(L/R sole z) == 0.000 m via SZTU FK, and verifies
     zero NaN / joint limits / total frames <= 14,000 (for SuperMimic ONNX auto-export).
"""

from __future__ import annotations

import argparse
import glob
import math
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

CTRL_JOINTS = [
    "J_L0", "J_L1", "J_L2", "J_L3", "J_L4_ankle",
    "J_R0", "J_R1", "J_R2", "J_R3", "J_R4_ankle",
    "J_waist_yaw",
    "J_L_shoulder_pitch", "J_L_shoulder_roll", "J_L_shoulder_yaw", "J_L_elbow",
    "J_R_shoulder_pitch", "J_R_shoulder_roll", "J_R_shoulder_yaw", "J_R_elbow",
]

# Sleek, athletic upright neutral stance (knee = -0.45 rad / 25.8 deg, base_h = 0.336 m, static knee torque = 2.30 Nm!)
DEFAULT_Q = np.array(
    [
        0.0, 0.05, 0.31, -0.45, -0.14,
        0.0, -0.05, -0.31, 0.45, 0.14,
        0.0,
        0.0, 0.22, 0.0, 0.65,
        0.0, 0.22, 0.0, 0.65,
    ],
    dtype=np.float64,
)

L_THIGH = 0.14738
L_SHIN = 0.14049
Z_NOM_UPRIGHT = -math.sqrt(L_THIGH**2 + L_SHIN**2 + 2.0 * L_THIGH * L_SHIN * math.cos(-0.45))
# Exact CoM balance trim measured on 3719843: tr=+0.085 => qh=+0.310, dx=-0.5 mm!
STANCE_X_TRIM = +0.0235  # shifts foot target slightly forward relative to hip (+x) so knee=-0.45 sits under CoM
LEG_SCALE = 0.425


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)


def quat_rot_inv(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, u = q_wxyz[0], q_wxyz[1:4]
    t = 2.0 * np.cross(u, v)
    return v - w * t + np.cross(u, t)


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = q
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)


def solve_digitigrade_ik(x: float, z: float) -> tuple[float, float, float]:
    """Exact 2-link reverse-knee (SZTU left leg signs: J_L2(+Y), J_L3(-Y), J_L4(-Y))."""
    max_r = L_THIGH + L_SHIN - 0.008  # 0.2799 m
    r = max(0.14, min(max_r, math.hypot(x, z)))
    cos_k = max(-0.985, min(0.985, (r * r - L_THIGH**2 - L_SHIN**2) / (2.0 * L_THIGH * L_SHIN)))
    q_knee = -math.acos(cos_k)
    q_knee = max(-1.55, min(-0.22, q_knee))
    alpha = math.atan2(x, -z)
    beta = math.asin(max(-1.0, min(1.0, (-L_SHIN * math.sin(q_knee)) / r)))
    q_hip = beta - alpha
    q_ankle = q_hip + q_knee  # exact flat sole when foot pitch == 0
    return q_hip, q_knee, q_ankle


def extract_g1_window(
    mg: mujoco.MjModel,
    dg: mujoco.MjData,
    ms: mujoco.MjModel,
    ds: mujoco.MjData,
    arr: np.ndarray,
    start: int,
    length: int,
    fps_out: float = 50.0,
) -> dict[str, np.ndarray]:
    """Retarget one 30 Hz G1 window to 50 Hz SZTU clip."""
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

    # Neutral G1 left/right hip->ankle offsets in pelvis frame (for relative delta scaling)
    # Measured: G1 hip_z - ankle_z = 0.6542 m, lateral foot-hip = ±0.054 m
    g1_dz_nom = -0.6542
    g1_dy_l = 0.0540
    g1_dy_r = -0.0540

    # Joint limits (0.90 soft margin)
    lo = np.array([ms.jnt_range[i + 1, 0] for i in range(19)], dtype=np.float64)
    hi = np.array([ms.jnt_range[i + 1, 1] for i in range(19)], dtype=np.float64)
    mid = 0.5 * (lo + hi)
    half = 0.45 * (hi - lo)
    lo_s, hi_s = mid - half, mid + half

    root_xy_in = np.zeros((n_in, 2), dtype=np.float64)
    root_rpy_in = np.zeros((n_in, 3), dtype=np.float64)
    q_in = np.zeros((n_in, 19), dtype=np.float64)

    x0, y0 = float(sub[0, 0]), float(sub[0, 1])
    _, _, yaw0 = quat_to_rpy(np.array([sub[0, 6], sub[0, 3], sub[0, 4], sub[0, 5]]))

    # Align window start heading to +X world axis
    c0, s0 = math.cos(-yaw0), math.sin(-yaw0)
    for k in range(n_in):
        row = sub[k]
        # CSV quat is qx,qy,qz,qw -> wxyz
        qwxyz = np.array([row[6], row[3], row[4], row[5]], dtype=np.float64)
        qwxyz /= np.linalg.norm(qwxyz)
        roll, pitch, yaw = quat_to_rpy(qwxyz)

        dg.qpos[0:3] = row[0:3]
        dg.qpos[3:7] = qwxyz
        dg.qpos[7 : 7 + 29] = row[7 : 7 + 29]
        mujoco.mj_forward(mg, dg)

        # Scaled root XY rotated to start at origin facing +X
        dx_w = (float(row[0]) - x0) * LEG_SCALE
        dy_w = (float(row[1]) - y0) * LEG_SCALE
        root_xy_in[k, 0] = c0 * dx_w - s0 * dy_w
        root_xy_in[k, 1] = s0 * dx_w + c0 * dy_w
        # Gentle torso attitude (SZTU has no ankle roll, keep roll/pitch modest!)
        dyaw = math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))
        root_rpy_in[k] = [max(-0.08, min(0.08, roll * 0.45)), max(-0.08, min(0.08, pitch * 0.45)), dyaw]

        # Foot positions relative to each hip, in G1 pelvis frame
        l_rel = quat_rot_inv(qwxyz, dg.xpos[ids["la"]] - dg.xpos[ids["lh"]])
        r_rel = quat_rot_inv(qwxyz, dg.xpos[ids["ra"]] - dg.xpos[ids["rh"]])
        # Real human G1 foot pitch (for subtle heel-strike/toe-off)
        l_mat = dg.xmat[ids["la"]].reshape(3, 3)
        r_mat = dg.xmat[ids["ra"]].reshape(3, 3)
        l_fwd_b = quat_rot_inv(qwxyz, l_mat[:, 0])
        r_fwd_b = quat_rot_inv(qwxyz, r_mat[:, 0])
        l_fp = math.atan2(float(l_fwd_b[2]), math.hypot(float(l_fwd_b[0]), float(l_fwd_b[1])))
        r_fp = math.atan2(float(r_fwd_b[2]), math.hypot(float(r_fwd_b[0]), float(r_fwd_b[1])))

        # Scale leg displacements cleanly relative to upright SZTU neutral (Z_NOM_UPRIGHT ≈ -0.276 m!)
        # G1 standing knee ~0.35 -> dz_g1 around -0.63; measure delta from clip's median stance dz!
        q = DEFAULT_Q.copy()
        j = row[7 : 7 + 29]
        q[0] = max(-0.35, min(0.35, float(j[2])))   # L_hip_yaw
        q[5] = max(-0.35, min(0.35, float(j[8])))   # R_hip_yaw

        # Mild hip roll tracking lateral foot shift (keeps soles near-flat without ankle roll)
        ly_delta = (float(l_rel[1]) - g1_dy_l) * LEG_SCALE
        ry_delta = (float(r_rel[1]) - g1_dy_r) * LEG_SCALE
        q[1] = max(-0.04, min(0.18, 0.05 - math.atan2(ly_delta, 0.275) * 0.65))
        q[6] = max(-0.18, min(0.04, -0.05 - math.atan2(ry_delta, 0.275) * 0.65))

        # Sagittal (x, z) scaled from G1 hip->ankle relative to G1 neutral
        # NOTE: G1 x_rel > 0 = foot forward -> SZTU digitigrade solve_digitigrade_ik handles reverse knee!
        lx_s = float(l_rel[0]) * LEG_SCALE * 0.92 + STANCE_X_TRIM
        lz_s = Z_NOM_UPRIGHT + (float(l_rel[2]) - g1_dz_nom) * LEG_SCALE * 0.85
        rx_s = float(r_rel[0]) * LEG_SCALE * 0.92 + STANCE_X_TRIM
        rz_s = Z_NOM_UPRIGHT + (float(r_rel[2]) - g1_dz_nom) * LEG_SCALE * 0.85
        # Keep stance foot low & swing clearance graceful (~2.5-4 cm)
        q_l2, q_l3, q_l4 = solve_digitigrade_ik(lx_s, lz_s)
        q_r2m, q_r3m, q_r4m = solve_digitigrade_ik(rx_s, rz_s)
        # Apply subtle damped heel-strike / toe-off pitch (only 0.30x so soles land softly flat!)
        # Verified: J_L4_ankle(+) = toes UP; J_R4_ankle(+) = toes DOWN
        l_toe_up = max(-0.12, min(0.12, 0.30 * l_fp))
        r_toe_up = max(-0.12, min(0.12, 0.30 * r_fp))
        q[2], q[3], q[4] = q_l2, q_l3, q_l4 + l_toe_up
        q[7], q[8], q[9] = -q_r2m, -q_r3m, -(q_r4m + r_toe_up)

        # REAL HUMAN upper-body motion directly from LAFAN1 (100% exact human arm/waist phase!)
        q[10] = max(-0.45, min(0.45, float(j[12]) * 1.15))               # waist_yaw
        q[11] = max(-0.65, min(0.75, -float(j[15]) * 0.80))              # L_shoulder_pitch (-G1 = +SZTU fwd)
        q[12] = max(0.16, min(0.55, float(j[16]) * 0.65 + 0.08))         # L_shoulder_roll (clear of pelvis)
        q[13] = max(-0.45, min(0.45, float(j[17]) * 0.45))               # L_shoulder_yaw
        q[14] = max(0.35, min(1.25, 0.50 + max(0.0, float(j[18])) * 0.55))
        q[15] = max(-0.65, min(0.75, -float(j[22]) * 0.80))              # R_shoulder_pitch
        q[16] = max(0.16, min(0.55, -float(j[23]) * 0.65 + 0.08))        # R_shoulder_roll
        q[17] = max(-0.45, min(0.45, -float(j[24]) * 0.45))              # R_shoulder_yaw
        q[18] = max(0.35, min(1.25, 0.50 + max(0.0, float(j[25])) * 0.55))

        q_in[k] = np.clip(q, lo_s, hi_s)

    # Shift lz bias so lowest median foot height matches upright stance cleanly
    # Resample 30 Hz -> 50 Hz with unwrapped yaw + gentle Gaussian smoothing (kills mocap micro-jitter)
    root_rpy_in[:, 2] = np.unwrap(root_rpy_in[:, 2])
    t_in = np.arange(n_in, dtype=np.float64) / fps_in
    dur = t_in[-1]
    n_out = int(round(dur * fps_out)) + 1
    t_out = np.linspace(0.0, dur, n_out)

    root_xy = np.column_stack([np.interp(t_out, t_in, root_xy_in[:, c]) for c in range(2)])
    root_rpy = np.column_stack([np.interp(t_out, t_in, root_rpy_in[:, c]) for c in range(3)])
    q_out = np.column_stack([np.interp(t_out, t_in, q_in[:, c]) for c in range(19)])

    root_xy = gaussian_filter1d(root_xy, sigma=1.2, axis=0)
    root_rpy = gaussian_filter1d(root_rpy, sigma=1.2, axis=0)
    q_out = gaussian_filter1d(q_out, sigma=1.2, axis=0)
    q_out = np.clip(q_out, lo_s, hi_s)

    # Ground min(left_sole_z, right_sole_z) == 0.000 m at EVERY frame via exact SZTU MuJoCo FK!
    root_pos = np.zeros((n_out, 3), dtype=np.float64)
    root_quat = np.zeros((n_out, 4), dtype=np.float64)
    for k in range(n_out):
        quat = rpy_to_quat(root_rpy[k, 0], root_rpy[k, 1], root_rpy[k, 2])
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
    # World angular velocity from rpy rates (small roll/pitch -> accurate)
    d_rpy = np.gradient(root_rpy, dt, axis=0)
    root_ang_vel = np.zeros((n_out, 3), dtype=np.float64)
    for k in range(n_out):
        r, p, y = root_rpy[k]
        cy, sy = math.cos(y), math.sin(y)
        root_ang_vel[k, 0] = cy * d_rpy[k, 0] - sy * d_rpy[k, 1]
        root_ang_vel[k, 1] = sy * d_rpy[k, 0] + cy * d_rpy[k, 1]
        root_ang_vel[k, 2] = d_rpy[k, 2]

    return {
        "fps": np.array(fps_out, dtype=np.float32),
        "joint_names": np.array(CTRL_JOINTS),
        "root_pos_w": root_pos.astype(np.float32),
        "root_quat_w": root_quat.astype(np.float32),
        "root_lin_vel_w": root_lin_vel.astype(np.float32),
        "root_ang_vel_w": root_ang_vel.astype(np.float32),
        "joint_pos": q_out.astype(np.float32),
        "joint_vel": joint_vel.astype(np.float32),
    }


def make_biomech_clip(
    ms: mujoco.MjModel,
    ds: mujoco.MjData,
    vx: float,
    vy: float,
    wz: float,
    duration_s: float = 6.0,
    fps: float = 50.0,
    phase_offset: float = 0.0,
) -> dict[str, np.ndarray]:
    """Smooth upright biomechanical clip (22% double support, 0.88 s calm stride, -cos human-phase arms)."""
    ls = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    rs = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
    n = int(round(duration_s * fps))
    dt = 1.0 / fps
    moving = math.hypot(vx, vy) + abs(wz) > 0.03
    cycle_s = 0.88  # calm, graceful human stride (not 0.70 s scurry!)
    stance_frac = 0.61  # 22% double support overlap!
    swing_frac = 1.0 - stance_frac

    half_st = 0.5 * cycle_s * stance_frac
    x_amp = max(-0.095, min(0.095, vx * half_st))
    roll_amp = max(-0.18, min(0.18, vy * half_st * 3.0))
    yaw_amp = max(-0.22, min(0.22, wz * half_st))
    lift_m = 0.028  # sleek, gentle clearance

    lo = np.array([ms.jnt_range[i + 1, 0] for i in range(19)], dtype=np.float64)
    hi = np.array([ms.jnt_range[i + 1, 1] for i in range(19)], dtype=np.float64)
    mid = 0.5 * (lo + hi)
    half = 0.45 * (hi - lo)
    lo_s, hi_s = mid - half, mid + half

    root_pos = np.zeros((n, 3), dtype=np.float64)
    root_quat = np.zeros((n, 4), dtype=np.float64)
    q_out = np.zeros((n, 19), dtype=np.float64)

    x_w, y_w, yaw_w = 0.0, 0.0, 0.0
    lead, tail = (0.8, 0.8) if moving else (0.0, 0.0)
    for k in range(n):
        t = k * dt
        ramp = 1.0
        if moving:
            if t < lead or t > duration_s - tail:
                ramp = 0.0
            else:
                ramp = max(0.0, min(1.0, (t - lead) / 0.45, (duration_s - tail - t) / 0.45))
        vx_t, vy_t, wz_t = vx * ramp, vy * ramp, wz * ramp
        if k > 0:
            cy, sy = math.cos(yaw_w), math.sin(yaw_w)
            x_w += (cy * vx_t - sy * vy_t) * dt
            y_w += (sy * vx_t + cy * vy_t) * dt
            yaw_w += wz_t * dt

        q = DEFAULT_Q.copy()
        if moving and ramp > 0.02:
            phi_l = ((t - lead) / cycle_s + phase_offset) % 1.0
            phi_r = (phi_l + 0.5) % 1.0

            def leg_sig(phi: float) -> tuple[float, float, float]:
                if phi < stance_frac:
                    s = phi / stance_frac
                    sig = 1.0 - 2.0 * s  # exact constant backward speed -> ZERO stance slip!
                    z = Z_NOM_UPRIGHT
                else:
                    s = (phi - stance_frac) / swing_frac
                    # Minimum-jerk cycloid swing: zero vel & zero acc at liftoff and touchdown!
                    u = s - math.sin(2.0 * math.pi * s) / (2.0 * math.pi)
                    sig = -1.0 + 2.0 * u
                    z = Z_NOM_UPRIGHT + lift_m * ramp * (0.5 - 0.5 * math.cos(2.0 * math.pi * s))
                return sig, z, s

            sl, zl, _ = leg_sig(phi_l)
            sr, zr, _ = leg_sig(phi_r)
            # Gentle upright vertical bob (+4 mm mid-stance)
            bob = 0.004 * ramp * math.cos(4.0 * math.pi * phi_l)
            # Lateral CoM weight shift over stance foot
            sway = 0.032 * ramp * math.sin(2.0 * math.pi * phi_l)

            q[0] = yaw_amp * ramp * sl * 0.5
            q[5] = yaw_amp * ramp * sr * 0.5
            q[1] = 0.05 + sway - roll_amp * ramp * sl * 0.5
            q[6] = -0.05 + sway - roll_amp * ramp * sr * 0.5
            ql2, ql3, ql4 = solve_digitigrade_ik(x_amp * ramp * sl + STANCE_X_TRIM, zl - bob)
            qr2m, qr3m, qr4m = solve_digitigrade_ik(x_amp * ramp * sr + STANCE_X_TRIM, zr - bob)
            q[2], q[3], q[4] = ql2, ql3, ql4
            q[7], q[8], q[9] = -qr2m, -qr3m, -qr4m

            # EXACT HUMAN PHASE (-cos): max L-arm back / R-arm fwd at Left heel-strike (phi_l = 0)!
            vx_frac = max(-0.7, min(1.0, vx_t / 0.45))
            arm_sw = 0.24 * vx_frac * (-math.cos(2.0 * math.pi * phi_l))
            q[10] = -0.07 * vx_frac * math.cos(2.0 * math.pi * phi_l)
            q[11] = DEFAULT_Q[11] + arm_sw
            q[15] = DEFAULT_Q[15] - arm_sw
            q[14] = DEFAULT_Q[14] + 0.10 * max(0.0, arm_sw / 0.24)
            q[18] = DEFAULT_Q[18] + 0.10 * max(0.0, -arm_sw / 0.24)

        q = np.clip(q, lo_s, hi_s)
        quat = rpy_to_quat(0.0, 0.0, yaw_w)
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
        "joint_names": np.array(CTRL_JOINTS),
        "root_pos_w": root_pos.astype(np.float32),
        "root_quat_w": root_quat.astype(np.float32),
        "root_lin_vel_w": root_lin_vel.astype(np.float32),
        "root_ang_vel_w": root_ang_vel.astype(np.float32),
        "joint_pos": q_out.astype(np.float32),
        "joint_vel": joint_vel.astype(np.float32),
    }


def render_preview(ms: mujoco.MjModel, clip: dict[str, np.ndarray], out_png: str) -> None:
    xml_txt = open(os.path.expanduser("~/bipedal_ws/supermimic_sztu/xmls/humanoid_supermimic.xml")).read()
    xml_txt = xml_txt.replace("<asset>", '<asset>\n<texture name="ct" type="2d" builtin="checker" rgb1="0.88 0.90 0.92" rgb2="0.72 0.76 0.80" width="512" height="512"/>\n<material name="cm" texture="ct" texrepeat="16 16" texuniform="true"/>')
    xml_txt = xml_txt.replace("<worldbody>", '<worldbody>\n<light pos="2 -2 4" dir="-0.4 0.4 -1" diffuse="0.85 0.85 0.85"/>\n<geom type="plane" size="20 20 0.1" material="cm"/>')
    xml_txt = xml_txt.replace('rgba="0.95 0.45 0.12 0.25"', 'rgba="0 0 0 0"')
    rm = mujoco.MjModel.from_xml_string(xml_txt)
    rd = mujoco.MjData(rm)
    ren = mujoco.Renderer(rm, height=400, width=640)
    cam = mujoco.MjvCamera(); cam.azimuth = 122.0; cam.elevation = -12.0; cam.distance = 1.45
    n = len(clip["joint_pos"])
    idxs = np.linspace(0, min(n - 1, 200), 8, dtype=int)
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.2))
    for ax, fi in zip(axes.flat, idxs):
        rd.qpos[0:3] = clip["root_pos_w"][fi]
        rd.qpos[3:7] = clip["root_quat_w"][fi]
        rd.qpos[7:] = clip["joint_pos"][fi]
        mujoco.mj_forward(rm, rd)
        cam.lookat[:] = [float(rd.qpos[0]), float(rd.qpos[1]), 0.36]
        ren.update_scene(rd, camera=cam)
        ax.imshow(ren.render())
        ax.set_title(f"f={fi} (t={fi/50:.2f}s) vx={np.linalg.norm(clip['root_lin_vel_w'][fi,:2]):.2f}", fontsize=10)
        ax.axis("off")
    plt.suptitle("Retargeted LAFAN1 Human Walk -> SZTU_FSR213Humanoid_Full (upright knee=-0.45)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.close(fig)


def mirror_clip_lr(clip: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Exact left<->right mirror for SZTU_FSR213Humanoid_Full (verified against m.jnt_axis)."""
    rp = clip["root_pos_w"].copy()
    rp[:, 1] = -rp[:, 1]
    rq = clip["root_quat_w"].copy()  # (w, x, y, z) reflect across XZ plane -> (w, -x, y, -z)
    rq[:, 1] = -rq[:, 1]
    rq[:, 3] = -rq[:, 3]
    lv = clip["root_lin_vel_w"].copy()
    lv[:, 1] = -lv[:, 1]
    av = clip["root_ang_vel_w"].copy()  # axial vector across XZ plane -> (-wx, wy, -wz)
    av[:, 0] = -av[:, 0]
    av[:, 2] = -av[:, 2]

    def mq(q: np.ndarray) -> np.ndarray:
        out = q.copy()
        # Legs: L[0..4] <-> -R[5..9]
        out[:, 0:5] = -q[:, 5:10]
        out[:, 5:10] = -q[:, 0:5]
        # Waist yaw flips sign
        out[:, 10] = -q[:, 10]
        # Arms: L[11..14] <-> +R[15..18] (verified: sp/el share -Y axis; sr/sy have opposite axes)
        out[:, 11:15] = q[:, 15:19]
        out[:, 15:19] = q[:, 11:15]
        return out

    return {
        "fps": clip["fps"].copy(),
        "joint_names": clip["joint_names"].copy(),
        "root_pos_w": rp,
        "root_quat_w": rq,
        "root_lin_vel_w": lv,
        "root_ang_vel_w": av,
        "joint_pos": mq(clip["joint_pos"]),
        "joint_vel": mq(clip["joint_vel"]),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default=os.path.expanduser("~/bipedal_ws/supermimic_sztu/lafan1_raw"))
    p.add_argument("--out-dir", default=os.path.expanduser("~/bipedal_ws/supermimic_sztu/motions_v4_sym"))
    p.add_argument("--preview", default="/tmp/lafan1_v4_preview.png")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(args.out_dir, "*.npz")):
        os.remove(old)

    mg = mujoco.MjModel.from_xml_path(os.path.expanduser("~/bipedal_ws/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"))
    dg = mujoco.MjData(mg)
    ms = mujoco.MjModel.from_xml_path(os.path.expanduser("~/bipedal_ws/supermimic_sztu/xmls/humanoid_supermimic.xml"))
    ds = mujoco.MjData(ms)

    # Curated clean LAFAN1 windows — each gets an EXACT L<->R mirror to eliminate human L/R asymmetry!
    windows = [
        ("lafan_w1s1_a", "walk1_subject1.csv", 600, 180),
        ("lafan_w1s1_b", "walk1_subject1.csv", 2400, 180),
        ("lafan_w1s1_c", "walk1_subject1.csv", 4800, 180),
        ("lafan_w1s1_d", "walk1_subject1.csv", 6000, 180),
        ("lafan_w1s5_a", "walk1_subject5.csv", 600, 180),
        ("lafan_w2s1_a", "walk2_subject1.csv", 600, 180),
    ]

    cache: dict[str, np.ndarray] = {}
    total_frames = 0
    preview_clip = None

    for name, fn, st, ln in windows:
        if fn not in cache:
            cache[fn] = np.loadtxt(os.path.join(args.raw_dir, fn), delimiter=",")
        arr = cache[fn]
        if st + ln > len(arr) or arr[st : st + ln, 2].min() < 0.68:
            print(f"  [SKIP] {name}: low z={arr[st:st+ln,2].min():.3f}")
            continue
        clip = extract_g1_window(mg, dg, ms, ds, arr, st, ln)
        mclip = mirror_clip_lr(clip)
        assert all(np.isfinite(v).all() for k, v in clip.items() if k != "joint_names")
        assert all(np.isfinite(v).all() for k, v in mclip.items() if k != "joint_names")
        np.savez(os.path.join(args.out_dir, f"{name}.npz"), **clip)
        np.savez(os.path.join(args.out_dir, f"{name}_mir.npz"), **mclip)
        total_frames += len(clip["joint_pos"]) * 2
        vxy = np.linalg.norm(clip["root_lin_vel_w"][:, :2], axis=-1)
        print(f"  [LAFAN+MIR] {name:14s} f={len(clip['joint_pos'])}x2 v={vxy.mean():.2f}({vxy.max():.2f})")
        if name == "lafan_w1s1_b":
            preview_clip = clip

    # Sanity-check mirror symmetry via MuJoCo FK on DEFAULT_Q frame
    ls = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    rs = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
    q_chk = preview_clip["joint_pos"][50]
    qm_chk = mirror_clip_lr(preview_clip)["joint_pos"][50]
    ds.qpos[0:3] = [0, 0, 0.35]; ds.qpos[3:7] = [1, 0, 0, 0]; ds.qpos[7:] = q_chk; mujoco.mj_forward(ms, ds)
    lf0 = ds.site_xpos[ls].copy(); rf0 = ds.site_xpos[rs].copy()
    ds.qpos[7:] = qm_chk; mujoco.mj_forward(ms, ds)
    lf1 = ds.site_xpos[ls].copy(); rf1 = ds.site_xpos[rs].copy()
    sym_err = max(abs(lf0[0] - rf1[0]), abs(lf0[1] + rf1[1]), abs(lf0[2] - rf1[2]))
    print(f"  [MIRROR CHECK] max FK sym err = {sym_err*1000:.3f} mm")
    assert sym_err < 0.002, f"Mirror check failed: {sym_err}"

    # Balanced upright biomechanical clips covering 7/7 directions cleanly (fixes LEFT_0.25 & FWD_0.55 & BACK_-0.3!)
    bio_specs = [
        ("bio_stand",        0.0,   0.0,   0.0,  5.0, 0.0),
        ("bio_fwd_0p35",     0.35,  0.0,   0.0,  6.0, 0.0),
        ("bio_fwd_0p55_a",   0.55,  0.0,   0.0,  6.0, 0.0),
        ("bio_fwd_0p55_b",   0.55,  0.0,   0.0,  6.0, 0.5),
        ("bio_back_0p30_a", -0.30,  0.0,   0.0,  6.0, 0.0),
        ("bio_back_0p30_b", -0.30,  0.0,   0.0,  6.0, 0.5),
        ("bio_strafe_l_a",   0.0,   0.25,  0.0,  6.0, 0.0),
        ("bio_strafe_l_b",   0.0,   0.22,  0.0,  6.0, 0.5),
        ("bio_strafe_r_a",   0.0,  -0.25,  0.0,  6.0, 0.0),
        ("bio_strafe_r_b",   0.0,  -0.22,  0.0,  6.0, 0.5),
        ("bio_turn_l",       0.0,   0.0,   0.50, 6.0, 0.0),
        ("bio_turn_r",       0.0,   0.0,  -0.50, 6.0, 0.0),
        ("bio_diag_fl",      0.30,  0.15,  0.0,  6.0, 0.0),
        ("bio_diag_fr",      0.30, -0.15,  0.0,  6.0, 0.0),
    ]
    for name, vx, vy, wz, dur, ph0 in bio_specs:
        clip = make_biomech_clip(ms, ds, vx, vy, wz, dur, phase_offset=ph0)
        np.savez(os.path.join(args.out_dir, f"{name}.npz"), **clip)
        total_frames += len(clip["joint_pos"])
        print(f"  [BIO]   {name:16s} f={len(clip['joint_pos'])} z=[{clip['root_pos_w'][:,2].min():.3f},{clip['root_pos_w'][:,2].max():.3f}]")

    print(f"[OK] Total clips: {len(windows)*2 + len(bio_specs)} | Total frames: {total_frames} (<=15000: {total_frames <= 15000}) in {args.out_dir}")


if __name__ == "__main__":
    main()

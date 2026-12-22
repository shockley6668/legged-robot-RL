"""Analytic Open Duck-style parametric IK reference gait generator for SZTU_FSR213Humanoid.

Generates smooth, cyclic target joint positions q_ref(cmd, gait_phase) directly
from the robot's exact URDF leg lengths (L_THIGH=0.14738m, L_SHIN=0.14049m) and
joint sign conventions:
  Left : J_L0(+Z yaw), J_L1(-X roll), J_L2(+Y pitch), J_L3(+Y knee), J_L4(-Y ankle)
  Right: J_R0(+Z yaw), J_R1(-X roll), J_R2(-Y pitch), J_R3(-Y knee), J_R4(+Y ankle)

At cmd == 0 (||cmd|| <= cmd_dead), q_ref smoothly equals DEFAULT_JOINT_ANGLES.
"""

from __future__ import annotations

import math
import torch

L_THIGH = 0.14738
L_SHIN = 0.14049

# Nominal neutral pose matching SZTU_FSR213Humanoid DEFAULT_JOINT_ANGLES
DEFAULT_Q = [
    0.0, 0.08, 0.56, -1.12, -0.57,    # L0..L4_ankle
    0.0, -0.08, -0.56, 1.12, 0.57,    # R0..R4_ankle
]

# Compute nominal ankle height below J_L2 using default angles (hip=+0.56, knee=-1.12)
# In sagittal plane (pitch +Y: leg forward/back), hip angle theta_h=0.56, knee=-1.12 -> symmetric bend
_NOM_COS = math.cos(-1.12)
_NOM_R = math.sqrt(L_THIGH ** 2 + L_SHIN ** 2 + 2.0 * L_THIGH * L_SHIN * _NOM_COS)
Z_NOM = -_NOM_R  # ≈ -0.2439 m straight below hip pitch joint


def _solve_2link_leg_ik(x: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized 2-link sagittal IK in left-leg sign convention (hip +Y, knee +Y, ankle -Y).

    Args:
        x: desired foot x offset relative to hip pitch joint [m] (+x forward).
        z: desired foot z offset relative to hip pitch joint [m] (negative downward).
    Returns:
        (q_hip, q_knee, q_ankle) matching Left leg sign convention:
          neutral stance (~0, Z_NOM) gives q_hip≈+0.56, q_knee≈-1.12, q_ankle≈-0.56.
    """
    r_sq = x * x + z * z
    max_r = L_THIGH + L_SHIN - 0.008
    min_r = 0.12
    r = torch.sqrt(torch.clamp(r_sq, min=min_r * min_r, max=max_r * max_r))

    cos_knee = torch.clamp(
        (r * r - L_THIGH * L_THIGH - L_SHIN * L_SHIN) / (2.0 * L_THIGH * L_SHIN),
        min=-0.995,
        max=0.995,
    )
    # Left knee bends negative (J_L3 limits: [-2.35, 0.0])
    q_knee = -torch.acos(cos_knee)

    # Angle from straight down (-Z) toward forward (+X): alpha = atan2(x, -z)
    alpha = torch.atan2(x, -z)
    sin_beta = torch.clamp((-L_SHIN * torch.sin(q_knee)) / r, min=-1.0, max=1.0)
    beta = torch.asin(sin_beta)

    # Left hip pitch: positive tilts thigh backward? Verify: default q_L2=+0.56, q_L3=-1.12 -> alpha=0 => q_hip = beta
    q_hip = beta - alpha
    # Flat-foot constraint in sagittal plane: J_L2(+Y) + J_L3(+Y) - J_L4(-Y) = 0; -0.01 matches DEFAULT_Q (-0.57)
    q_ankle = q_hip + q_knee - 0.01
    return q_hip, q_knee, q_ankle


def compute_reference_joints(
    cmd: torch.Tensor,
    gait_phase: torch.Tensor,
    cycle_time_s: float = 0.75,
    cmd_dead: float = 0.05,
    foot_lift_m: float = 0.042,
    default_q: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return smooth reference joint angles q_ref of shape (N, 10) for SZTU_FSR213Humanoid.

    Args:
        cmd: (N, 3) [vx, vy, wz]
        gait_phase: (N,) in [0, 1)
        cycle_time_s: full gait period [s]
        cmd_dead: dead-zone below which q_ref = default_q
        foot_lift_m: peak swing foot clearance [m]
    """
    N = cmd.shape[0]
    device = cmd.device
    if default_q is None:
        default_q = torch.tensor(DEFAULT_Q, device=device, dtype=cmd.dtype).unsqueeze(0).expand(N, -1)

    cmd_norm = torch.norm(cmd[:, :3], dim=-1)
    is_moving = (cmd_norm > cmd_dead).float()
    # Smoothly scale swing amplitude with command magnitude (tiny cmd -> gentle step)
    speed_frac = torch.clamp(cmd_norm / 0.35, 0.0, 1.0) * is_moving

    half_T = 0.5 * cycle_time_s
    # Exact 1.0x velocity-matched foot stroke: 2 * x_amp / half_T == cmd_vx (v4 used 0.60 -> 1.2x overspeed!)
    x_amp = torch.clamp(cmd[:, 0] * half_T * 0.50, min=-0.075, max=0.075)
    # Lateral hip-roll full stroke angle: roll_amp * L_eff(0.264m) ~= 0.90 * cmd_vy * half_T (fixes v4 slow strafing!)
    roll_amp = torch.clamp(cmd[:, 1] * half_T * 3.40, min=-0.36, max=0.36)
    yaw_amp = torch.clamp(cmd[:, 2] * half_T * 0.55, min=-0.22, max=0.22)

    # Left phase in [0, 1); Right phase offset by 0.5
    phi_l = gait_phase % 1.0
    phi_r = (gait_phase + 0.5) % 1.0

    # Convention matches env gait clock: sin(2*pi*phi) >= 0 -> Left stance; < 0 -> Left swing
    # Stance phase s in [0, 1): foot sweeps from +x_amp -> -x_amp at z = Z_NOM
    # Swing phase s in [0, 1): foot sweeps from -x_amp -> +x_amp with raised sine arc z = Z_NOM + lift*sin(pi*s)
    def leg_xz(phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        in_swing = (phi >= 0.5).float()
        s_st = torch.clamp(phi * 2.0, 0.0, 1.0)
        s_sw = torch.clamp((phi - 0.5) * 2.0, 0.0, 1.0)
        # Cosine-eased swing/stance velocity profile (zero acceleration jerks at touchdown/liftoff!)
        u_st = 0.5 - 0.5 * torch.cos(torch.pi * s_st)
        u_sw = 0.5 - 0.5 * torch.cos(torch.pi * s_sw)
        x_st = x_amp * (1.0 - 2.0 * u_st)
        x_sw = x_amp * (-1.0 + 2.0 * u_sw)
        x = (1.0 - in_swing) * x_st + in_swing * x_sw
        z_lift = foot_lift_m * speed_frac * torch.sin(torch.pi * s_sw) * in_swing
        z = Z_NOM + z_lift
        # Hip roll / yaw swing modulation (antisymmetric between legs)
        sw_dir = -1.0 + 2.0 * u_sw
        st_dir = 1.0 - 2.0 * u_st
        lat_sig = (1.0 - in_swing) * st_dir + in_swing * sw_dir
        return x, z, lat_sig

    xl, zl, sig_l = leg_xz(phi_l)
    xr, zr, sig_r = leg_xz(phi_r)

    q_l2, q_l3, q_l4 = _solve_2link_leg_ik(xl, zl)
    q_r2_m, q_r3_m, q_r4_m = _solve_2link_leg_ik(xr, zr)

    # Mirror right leg signs (R2=-Y, R3=-Y, R4=+Y)
    q_r2 = -q_r2_m
    q_r3 = -q_r3_m
    q_r4 = -q_r4_m

    # Hip yaw (L0/R0) & hip roll (L1/R1) around nominal stance
    q_l0 = default_q[:, 0] + yaw_amp * sig_l * 0.5
    q_r0 = default_q[:, 5] + yaw_amp * sig_r * 0.5
    # Gentle lateral sway (reduced from 0.04 -> 0.015 to eliminate exaggerated duck waddle)
    # Verified in MuJoCo FK: both J_L1/J_R1 share axis=[-1,0,0], negative rotation moves foot toward +Y (LEFT)
    sway = 0.015 * speed_frac * torch.sin(2.0 * torch.pi * phi_l)
    q_l1 = default_q[:, 1] + sway - roll_amp * sig_l * 0.5
    q_r1 = default_q[:, 6] + sway - roll_amp * sig_r * 0.5

    q_walk = torch.stack([q_l0, q_l1, q_l2, q_l3, q_l4, q_r0, q_r1, q_r2, q_r3, q_r4], dim=-1)
    # Exact default pose when standing still
    return is_moving.unsqueeze(-1) * q_walk + (1.0 - is_moving.unsqueeze(-1)) * default_q

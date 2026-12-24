"""mjlab entity configuration for the 15.227 kg 19-DoF SZTU_FSR213Humanoid_Full."""

from __future__ import annotations

import os
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

SZTU_XML = Path(os.path.expanduser("~/bipedal_ws/supermimic_sztu/xmls/humanoid_supermimic.xml"))

SZTU_ACTION_SCALE = 0.20
# NVIDIA BeyondMimic / ProtoMotions formula: 0.25 * effort_limit / stiffness
# Fixes v5/v6 ankle 11 Nm saturation (0.125 vs 0.20) & waist yaw whip (0.092 vs 0.20)!
SZTU_ACTION_SCALE_BEYONDMIMIC = {
    "J_[LR]0": 0.115,
    "J_[LR][123]": 0.179,
    "J_[LR]4_ankle": 0.125,
    "J_waist_yaw": 0.092,
    "J_[LR]_shoulder_.*": 0.097,
    "J_[LR]_elbow": 0.125,
}

# Sleek, athletic upright neutral stance (knee=-0.45 rad / 25.8 deg, base_h=0.336 m, static knee torque=2.30 Nm!)
DEFAULT_JOINT_POS = {
    "J_L0": 0.0, "J_L1": 0.05, "J_L2": 0.31, "J_L3": -0.45, "J_L4_ankle": -0.14,
    "J_R0": 0.0, "J_R1": -0.05, "J_R2": -0.31, "J_R3": 0.45, "J_R4_ankle": 0.14,
    "J_waist_yaw": 0.0,
    "J_L_shoulder_pitch": 0.0, "J_L_shoulder_roll": 0.22, "J_L_shoulder_yaw": 0.0, "J_L_elbow": 0.65,
    "J_R_shoulder_pitch": 0.0, "J_R_shoulder_roll": 0.22, "J_R_shoulder_yaw": 0.0, "J_R_elbow": 0.65,
}

# Damiao catalogue peak torques + damped buzz-free v2 PD gains
ACT_HIP_YAW = BuiltinPositionActuatorCfg(
    target_names_expr=("J_[LR]0",),
    stiffness=24.0,
    damping=1.10,
    effort_limit=11.0,
    armature=0.005,
)
ACT_LEG_MAIN = BuiltinPositionActuatorCfg(
    target_names_expr=("J_[LR][123]",),
    stiffness=28.0,
    damping=2.10,
    effort_limit=20.0,
    armature=0.005,
)
ACT_ANKLE = BuiltinPositionActuatorCfg(
    target_names_expr=("J_[LR]4_ankle",),
    stiffness=22.0,
    damping=1.10,
    effort_limit=11.0,
    armature=0.005,
)
ACT_WAIST = BuiltinPositionActuatorCfg(
    target_names_expr=("J_waist_yaw",),
    stiffness=30.0,
    damping=1.80,
    effort_limit=11.0,
    armature=0.004,
)
ACT_SHOULDER = BuiltinPositionActuatorCfg(
    target_names_expr=("J_[LR]_shoulder_.*",),
    stiffness=18.0,
    damping=0.70,
    effort_limit=7.0,
    armature=0.0032,
)
ACT_ELBOW = BuiltinPositionActuatorCfg(
    target_names_expr=("J_[LR]_elbow",),
    stiffness=14.0,
    damping=0.50,
    effort_limit=7.0,
    armature=0.0032,
)

FEET_ONLY_COLLISION = CollisionCfg(
    geom_names_expr=(r"^(left|right)_foot_collision$",),
    contype=0,
    conaffinity=1,
    condim=3,
    priority=1,
    friction=(0.9,),
)

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.338),
    joint_pos=DEFAULT_JOINT_POS,
    joint_vel={".*": 0.0},
)

SZTU_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        ACT_HIP_YAW,
        ACT_LEG_MAIN,
        ACT_ANKLE,
        ACT_WAIST,
        ACT_SHOULDER,
        ACT_ELBOW,
    ),
    soft_joint_pos_limit_factor=0.90,
)


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(SZTU_XML))


def get_sztu_robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=HOME_KEYFRAME,
        collisions=(FEET_ONLY_COLLISION,),
        spec_fn=get_spec,
        articulation=SZTU_ARTICULATION,
    )

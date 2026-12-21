"""Configuration for SZTU_FSR213Humanoid (headless 10-DoF biped) in Isaac Lab."""

from __future__ import annotations

import os
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF_PATH = os.path.join(
    _REPO_ROOT,
    "resources",
    "SZTU_FSR213Humanoid",
    "urdf",
    "SZTU_FSR213Humanoid.urdf",
)

JOINT_NAMES = [
    "J_L0", "J_L1", "J_L2", "J_L3", "J_L4_ankle",
    "J_R0", "J_R1", "J_R2", "J_R3", "J_R4_ankle",
]

DEFAULT_JOINT_ANGLES = {
    "J_L0": 0.0,
    "J_L1": 0.08,
    "J_L2": 0.56,
    "J_L3": -1.12,
    "J_L4_ankle": -0.57,
    "J_R0": 0.0,
    "J_R1": -0.08,
    "J_R2": -0.56,
    "J_R3": 1.12,
    "J_R4_ankle": 0.57,
}

SZTU_FSR213HUMANOID_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/SZTU_FSR213Humanoid",
    spawn=sim_utils.UrdfFileCfg(
        asset_path=URDF_PATH,
        fix_base=False,
        merge_fixed_joints=True,
        self_collision=False,
        make_instanceable=True,
        force_usd_conversion=False,
        collision_from_visuals=False,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=0.0, damping=0.0
            )
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.305),
        rot=(0.0, 0.0, 0.0, 1.0),  # (x, y, z, w) — UPRIGHT in Isaac Lab 3.0!
        joint_pos=DEFAULT_JOINT_ANGLES,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hip_yaw": ImplicitActuatorCfg(
            joint_names_expr=["J_[LR]0"],
            effort_limit_sim=12.0,
            velocity_limit_sim=20.0,
            stiffness=15.0,
            damping=0.3,
        ),
        "leg_main": ImplicitActuatorCfg(
            joint_names_expr=["J_[LR][123]"],
            effort_limit_sim=20.0,
            velocity_limit_sim=20.0,
            stiffness=15.0,
            damping=0.65,
        ),
        "ankle": ImplicitActuatorCfg(
            joint_names_expr=["J_[LR]4_ankle"],
            effort_limit_sim=12.0,
            velocity_limit_sim=20.0,
            stiffness=13.0,
            damping=0.3,
        ),
    },
)


@configclass
class SZTU_FSR213HumanoidSceneCfg(InteractiveSceneCfg):
    """Declarative Isaac Lab 3.0 scene config (auto-cloned across all num_envs)."""

    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = SZTU_FSR213HUMANOID_CFG

    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/SZTU_FSR213Humanoid/.*",
        history_length=3,
        update_period=0.005,
        track_air_time=True,
    )

    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8)),
    )


@configclass
class EventCfg:
    """Domain randomization events applied by DirectRLEnv."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "static_friction_range": (0.6, 1.25),
            "dynamic_friction_range": (0.5, 1.1),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )


@configclass
class SZTU_FSR213HumanoidEnvCfg(DirectRLEnvCfg):
    # Environment
    episode_length_s = 20.0
    decimation = 4
    action_scale = 0.25
    clip_actions = 2.0
    action_space = 10
    observation_space = 41  # actor proprio: ang_vel(3)+proj_grav(3)+cmd(3)+dof_pos(10)+dof_vel(10)+last_act(10)+gait_clock(2)
    critic_obs_space = 56   # asymmetric critic: actor(41) + lin_vel(3) + feet_contacts(2) + motor_strength(10)
    state_space = 30        # wm_state for SuperMimic WM compatibility

    # Domain randomization events
    events: EventCfg = EventCfg()

    # Simulation (dt=0.005 -> policy 50Hz with decimation=4)
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=0.005,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    scene: SZTU_FSR213HumanoidSceneCfg = SZTU_FSR213HumanoidSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=True
    )

    # Observation scales (aligned with original legged_robot_config.py)
    obs_scale_ang_vel = 0.25
    obs_scale_lin_vel = 2.0
    obs_scale_dof_pos = 1.0
    obs_scale_dof_vel = 0.05

    # Commands (modern Unitree/Booster sampling: ~20% zero-velocity + dead-zone)
    cmd_resample_time_s = 8.0
    cmd_lin_vel_x = (-0.8, 0.8)
    cmd_lin_vel_y = (-0.5, 0.5)
    cmd_ang_vel_yaw = (-0.8, 0.8)
    cmd_dead = 0.05
    stop_rate = 0.20

    # Noise & Domain Randomization (disturbance rejection + Sim2Real robustness)
    add_obs_noise = True
    noise_ang_vel = 0.2
    noise_gravity = 0.05
    noise_dof_pos = 0.03
    noise_dof_vel = 1.5
    enable_push = True
    push_interval_s = 4.0
    max_push_vel_xy = 0.55
    max_push_ang_vel = 0.35
    motor_strength_range = (0.85, 1.15)
    action_noise_std = 0.01

    # v3_balanced: sweet spot between v1 (walked well, jittery) and v2 (statue, zero jitter)
    tracking_sigma = 0.25
    base_height_target = 0.29
    max_contact_force = 120.0
    min_base_height = 0.16
    touch_thr = 10.0  # N
    target_air_time = 0.32  # s (matches 0.75s cycle, 0.20 overlap)
    soft_dof_pos_limit = 0.9

    rew_alive = 0.15
    rew_tracking_lin_vel = 3.0   # strong pull to actually walk cleanly
    rew_tracking_ang_vel = 1.8
    rew_orientation = -2.5       # proj_grav_xy^2
    rew_base_height = -12.0      # (z - 0.29)^2
    rew_ang_vel_xy = -0.06
    rew_lin_vel_z = -2.0
    rew_hip_pos = -0.6
    rew_action_rate = -0.025         # calm without freezing legs
    rew_action_smoothness = -0.008   # gentle 2nd-order smoothing
    rew_dof_vel = -1e-4              # light joint damping
    rew_dof_acc = -3e-7
    rew_torques = -2e-5
    rew_dof_pos_limit = -2.0
    rew_feet_contact_force = -0.012  # softens heel strikes without preventing steps
    rew_termination = -2.0           # applied once per termination

    # Gait Phase / Clock rewards: [alt] when moving, [1, 1] when cmd == 0
    gait_cycle_time_s = 0.75     # ~1.33 Hz unhurried natural cadence
    gait_stance_overlap = 0.20   # smooth double-support phase transition
    rew_gait_contact = 1.5
    rew_stand_still = -1.0       # locks default pose at cmd==0
    rew_stand_vel = -0.8         # kills standing xy & yaw jitter (proven on v2!)
    rew_feet_air_time = 1.0      # encourages clean foot lift when moving
    rew_feet_orientation = -1.5  # keeps both feet flat parallel to ground
    rew_foot_slip = -0.25

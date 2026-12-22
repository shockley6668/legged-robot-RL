<div align="center">

# SZTU_FSR213Humanoid — Bipedal RL

**Headless 10-DoF Bipedal Robot Reinforcement Learning Framework**
Built on **Isaac Sim 6.2 + Isaac Lab 3.0**, structured like **LeRobot** — pick any algorithm from one unified `main.py`.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<img src="assets/robot/workflow_overview.jpeg" width="88%" alt="Workflow: Simulation Training, Cross-Engine Validation, Real-World Deployment"/>

</div>

---

## Demos (1.0× Real-Time)

| Real Robot (RDK X5 + STM32H7) | Locomotion (`v5_graceful_openduck`) | Hardware-Safe Crouch-to-Stand (`crouch_stand_v1`) |
| :---: | :---: | :---: |
| <img src="assets/demos/real_robot_walk.gif" height="270" alt="Real robot walking in lab"/> | <img src="assets/demos/v5_walk_1x.gif" height="270" alt="v5 Open Duck IK locomotion"/> | <img src="assets/demos/crouch_stand_1x.gif" height="270" alt="Hardware-safe two-foot crouch to stand"/> |
| Physical deployment with game controller | `0/144` falls, `0.62 s` cycle, dead-still at `cmd=0` | `0/64` falls, hip/knee `5.6–8.1 Nm`, zero assist |

<div align="center">
  <img src="assets/demos/v5_waveforms.png" width="90%" alt="v5_graceful_openduck multi-command waveforms"/>
  <br><sub><b>v5_graceful_openduck</b>: stand (0–4s) → forward 0.45 m/s (4–8s) → strafe 0.25 m/s (8–12s) → yaw 0.5 rad/s (12–16s) → stop (16–20s). Flat zero-jitter standing and soft touchdowns near 95 N.</sub>
</div>

---

## Hardware Platform

Hardware build guide & design details: [Zero to One: Building a Bipedal Robot with the RDK X5 (D-Robotics Forum)](https://forum-en.d-robotics.cc/t/zero-to-one-the-guide-to-building-a-bipedal-robot-with-the-rdk-x5/484)

| CAD Model (Headless, TB47 CoM Preserved) | Real-World Decoupled Architecture |
| :---: | :---: |
| <img src="assets/robot/robot_cad.jpeg" height="260" alt="Headless biped CAD"/> | <img src="assets/robot/system_architecture.jpeg" height="260" alt="RDK X5 + STM32H7 architecture"/> |

- **Robot**: `SZTU_FSR213Humanoid` (`8.92 kg`, `L ≈ 0.31 m`, 10-DoF legs: hip yaw/roll/pitch, knee, ankle pitch).
- **Actuators**: `20 Nm` hip roll/pitch & knee (`kp=15, kd=0.65`), `12 Nm` hip yaw & ankle (`kp=15/13, kd=0.3`).
- **Compute**: High-level **RDK X5** (`50 Hz` ONNX inference) ↔ MAVLink V2 Lite ↔ Low-level **STM32H7** (`500 Hz` CAN + BMI088 IMU).
- **Battery**: DJI TB47 (`1.0 kg`) visual hidden in URDF; physical mass/CoM kept at rear cover `(-0.14, 0, 0.06)`.

---

## Repository Structure (LeRobot-Style)

```text
legged-robot-RL/
├── main.py                      # Unified CLI entry point (--algo <name>)
├── pyproject.toml               # Package metadata
├── assets/
│   ├── robot/                   # Workflow, CAD, system architecture, assembly photo
│   └── demos/                   # 1.0× real-time GIFs & velocity/force waveforms
├── resources/
│   └── biped/                   # Headless URDF + STL meshes
├── checkpoints/                 # Resumable .pt checkpoints & self-contained .onnx models
└── biped_rl/
    ├── registry.py              # @register_algo registry (lazy Isaac Lab imports)
    ├── robots/
    │   └── biped.py             # ArticulationCfg, SceneCfg, EventCfg (Sim2Real DR), EnvCfg
    ├── envs/
    │   ├── velocity_env.py      # Velocity-tracking env (gait clock + Open Duck IK + latency/bias DR)
    │   ├── crouch_stand_env.py  # Hardware-safe two-foot crouch-to-stand env
    │   └── reference_gait.py    # Analytic 2-link sagittal IK reference gait generator
    ├── algos/                   # One subfolder per algorithm (LeRobot-style)
    │   ├── base.py              # AlgoSpec dataclass
    │   ├── rsl_rl_ppo/          # Official rsl_rl PPO baseline (no IK imitation)
    │   │   ├── __init__.py
    │   │   └── trainer.py
    │   ├── openduck_ik/         # rsl_rl PPO + Open Duck analytic IK imitation + Sim2Real DR
    │   │   ├── __init__.py
    │   │   └── trainer.py
    │   ├── crouch_stand/        # Hardware-safe two-foot crouch-to-stand PPO
    │   │   ├── __init__.py
    │   │   └── trainer.py
    │   ├── supermimic/          # Experimental world-model + BPTT
    │   │   ├── __init__.py
    │   │   ├── runner.py
    │   │   └── world_model.py
    │   └── nablapo/             # NablaPO first-order differentiable engine adapter
    │       ├── __init__.py
    │       └── trainer.py
    └── utils/
        └── export_onnx.py       # Single-file ONNX exporter (dynamo=False, baked normalizer)
```

---

## Quickstart

### 1. List Registered Algorithms (no Isaac Sim required)
```bash
python main.py --list-algos
```

| `--algo` | Backend | Obs → Act | Default Iters | Notes |
| --- | --- | :---: | :---: | --- |
| `openduck_ik` *(default)* | Isaac Lab 3.0 + `rsl_rl` | `41 → 10` | `3500` | Recommended walking policy (Open Duck IK + Sim2Real DR) |
| `rsl_rl_ppo` | Isaac Lab 3.0 + `rsl_rl` | `41 → 10` | `3000` | Pure gait-clock PPO baseline (`use_imitation=False`) |
| `crouch_stand` | Isaac Lab 3.0 + `rsl_rl` | `36 → 10` | `800` | Gentle two-foot crouch → stand (zero assist) |
| `supermimic` | Isaac Lab 3.0 + WM/BPTT | `41 → 10` | `500` | Experimental learned world-model BPTT |
| `nablapo` | `sailab-ai/NablaPO` (JAX) | `41 → 10` | `2000` | Calls `nablapo-train` in a separate CUDA 12 JAX venv |

### 2. Train & Resume
```bash
export OMNI_KIT_ACCEPT_EULA=YES

# Train locomotion (Open Duck IK + Sim2Real DR)
python main.py --algo openduck_ik --num_envs 4096 --max_iterations 3500 --run_name my_walk

# Resume locomotion from a full .pt checkpoint (actor, critic, optimizer, iter)
python main.py --algo openduck_ik --num_envs 4096 --max_iterations 1000 \
  --resume checkpoints/walk_v5_openduck.pt \
  --run_name resume_walk

# Train or resume hardware-safe two-foot crouch-to-stand
python main.py --algo crouch_stand --num_envs 4096 --max_iterations 800 --run_name crouch_v2

# Pure gait-clock baseline (no IK imitation)
python main.py --algo rsl_rl_ppo --num_envs 4096 --max_iterations 3000 --run_name baseline
```

### 3. Adding a New Algorithm (LeRobot-Style)
Create `biped_rl/algos/my_algo/` with `trainer.py` and `__init__.py`, register `run_my_algo(args, extra_argv)` via `@register_algo(...)` in `__init__.py`, and import `my_algo` inside `biped_rl/registry.py`. It automatically shows up in `python main.py --list-algos` and `--algo my_algo`.

---

## Pretrained Checkpoints (`checkpoints/`)

Every `.pt` checkpoint stores the full resumable `rsl_rl` training state (`actor_state_dict`, `critic_state_dict`, `optimizer_state_dict`, `iter`, `infos`). Every `.onnx` file is standalone (`EmpiricalNormalization` baked in, zero `.data` sidecar).

| File | Policy | Obs → Act | Gait Cycle | Benchmark Summary |
| --- | --- | :---: | :---: | --- |
| `walk_v5_openduck.{pt,onnx}` | Walking | `41 → 10` | **`0.62 s`** | `0/144` falls, `WALK_FWD_0.4` `fz_pk=138.6 N` / `tau_pk=8.6 Nm`, `WALK_BACK_-0.3` `fz_pk=84.9 N` |
| `walk_v3_baseline.onnx` | Walking baseline | `41 → 10` | `0.75 s` | Dead-still `cmd=0`, higher impact (`200–236 N`) |
| `crouch_stand_v1.{pt,onnx}` | Crouch → Stand | `36 → 10` | — | `0/64` falls (25%–100% squat), hip/knee `5.6–8.1 Nm`, `sum Fz=121–160 N` |

### Benchmarks (`v3` vs `v4` vs `v5`, deterministic ONNX eval, 16 envs/scenario)

| Scenario | `v3` (`0.75 s`) | `v4` (`0.75 s`) | **`v5` (`0.62 s`)** |
| --- | :---: | :---: | :---: |
| `STAND_ZERO` | `0/0/0` · `44.7 N` | `0/0/0` · `45.3 N` | **`0/0/0` · `46.0 N`** |
| `WALK_FWD_0.4` | `vx=+0.393` · `223.6 N` · `11.1 Nm` | `vx=+0.467` · `167.0 N` · `12.0 Nm` | **`vx=+0.421` · `138.6 N` · `8.6 Nm`** |
| `WALK_FWD_0.7` | `vx=+0.644` · `200.4 N` | `vx=+0.637` · `129.7 N` | **`vx=+0.660` · `142.2 N`** |
| `WALK_BACK_-0.3` | `vx=-0.239` · `162.0 N` | `vx=-0.299` · `190.6 N` | **`vx=-0.290` · `84.9 N`** |
| `SIDE_LEFT_0.25` | `vy=+0.206` · `210.3 N` | `vy=+0.099` · `226.8 N` | **`vy=+0.155` · `166.7 N`** |
| `TURN_YAW_0.5` | `wz=+0.432` · `183.0 N` | `wz=+0.492` · `209.4 N` | **`wz=+0.467` · `119.2 N` · `6.5 Nm`** |
| `PUSH_WALK_0.5xy` | `235.9 N` (`2/16` falls) | `226.1 N` (`0/16`) | **`218.6 N` (`0/16`)** |
| **Total Falls** | `2/144` | `0/144` | **`0/144`** |

---

## Observation & Action Interface (`50 Hz`, `dt=0.005`, `decimation=4`)

- **Locomotion Actor (`41`)**: `ang_vel*0.25 (3)`, `proj_grav (3)`, `[cmd_xy*2.0, cmd_wz*0.25] (3)`, `dof_pos_rel (10)`, `dof_vel*0.05 (10)`, `last_action (10)`, `[sin(2πφ), cos(2πφ)] (2)`.
- **Crouch-to-Stand Actor (`36`)**: same without `cmd (3)` and `gait_clock (2)`.
- **Joint Order (`10`)**: `J_L0, J_L1, J_L2, J_L3, J_L4_ankle, J_R0, J_R1, J_R2, J_R3, J_R4_ankle`.
- **Targets**: `default_joint_pos + action_scale * action` (`action_scale=0.25` for walking, `0.40` for crouch-to-stand).
- **Note**: `biped_rl/robots/biped.py` currently uses the latest `v6_sim2real` config (`gait_cycle_time_s=0.82`, `0–20 ms` latency DR, mass/CoM/kp/kd/armature/friction DR, encoder/IMU bias, `12 Nm` ankle protection). Deploy `v5_graceful_openduck.onnx` with **`gait_cycle_time_s=0.62`**.

---

## License

This repository is released under the [MIT License](LICENSE).

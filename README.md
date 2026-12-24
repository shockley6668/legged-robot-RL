<div align="center">

# SZTU_FSR213Humanoid — Bipedal RL

**Headless 10-DoF Bipedal Robot Reinforcement Learning Framework**
Built on **Isaac Sim 6.2 + Isaac Lab 3.0**, structured like **LeRobot** — pick any algorithm from one unified `main.py`.
Now with a **full-humanoid design** (upper body, grippers, CAD, URDF, MJCF) in [`humanoid/`](#full-humanoid-humanoid).

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<img src="assets/robot/workflow_overview.jpeg" width="88%" alt="Workflow: Simulation Training, Cross-Engine Validation, Real-World Deployment"/>

</div>

---

## Demos (1.0× Real-Time)

| Real Robot (RDK X5 + STM32H7) | Locomotion (`walk_v7` · MuJoCo 1.0×) | Hardware-Safe Crouch-to-Stand (`crouch_stand_v1`) |
| :---: | :---: | :---: |
| <img src="assets/demos/real_robot_walk.gif" height="270" alt="Real robot walking in lab"/> | <img src="assets/demos/v7_walk_1x.gif" height="270" alt="v7 mild Sim2Real locomotion in MuJoCo"/> | <img src="assets/demos/crouch_stand_1x.gif" height="270" alt="Hardware-safe two-foot crouch to stand"/> |
| Physical deployment with game controller | **`0/624` falls** (lag + bias + `±1.2 cm` bumps), `0.66 s` cycle | `0/64` falls, hip/knee `5.6–8.1 Nm`, zero assist |

<div align="center">
  <img src="assets/demos/v7_waveforms.png" width="90%" alt="v7_mild_sim2real MuJoCo zero-shot waveforms"/>
  <br><sub><b>walk_v7</b> (default flat-ground policy, MuJoCo zero-shot, 1.0× real-time): stand (0–2.5s) → fwd 0.4 (2.5–7.5s) → fwd 0.7 (7.5–10.5s) → yaw 0.5 (10.5–13s) → strafe 0.25 (13–15.5s) → back -0.3 (15.5–18s) → stop (18–20s). Flat zero-jitter standing (44 N/foot, ±1 Nm ankle) and clean alternating steps (100–110 N, ±6 Nm ankle).</sub>
</div>

### Experimental: Blind Stairs Climbing (`stairs_blind_v2`, 1.0× MuJoCo)

> **`walk_v7` remains the default flat-ground policy.** The demo below is an experimental 6-frame blind proprioceptive policy (`6×41=246 → 10`, weights kept off `checkpoints/` default for now).

| `4 cm × 5` Blind Stairs (`1.0×` MuJoCo, CAD-Clean) | Waveforms (`x/y`, `z`, `hip_yaw`, `Fz`) |
| :---: | :---: |
| <img src="assets/demos/stairs_v2_4cm_1x.gif" height="260" alt="stairs_blind_v2 climbing 4cm x 5 stairs in MuJoCo"/> | <img src="assets/demos/stairs_v2_4cm_waveforms.png" height="260" alt="stairs_blind_v2 4cm waveforms"/> |
| [Download MP4 (`1.0×`, `960×540`, `14.0 s`)](assets/demos/stairs_v2_4cm_1x.mp4) | `REACHED_TOP=True`, `fell=False`, `\|y\|<0.14 m` on climb (`0.29 m` max), `FzPk=282.2 N` |

**Honest status & limitations**:
- **`4 cm × 5` (passed)**: Climbed straight onto the green top landing (`max_z=0.547 m` vs `0.505 m`), crossed down the backside, and stopped upright (`x=4.37 m`, steady `hip_yaw` within `±5–8°`, brief `±24°` edge spikes).
- **Heading drift caveat**: Because it is fully blind (no depth camera / heading loop), slight lateral drift still appears (`3 cm × 5` reached the landing but drifted right off the `y=-1.0 m` side edge with a `495.8 N` drop spike, `fell=False`).
- **Blind ceiling**: `5 cm × 5` failed at step 4 (`fell=True`). For `5–8 cm` stairs and straight tracking, a forward `RayCaster` / depth-camera perception policy + heading feedback is recommended.

---

## Hardware Platform

Hardware build guide & design details: [Zero to One: Building a Bipedal Robot with the RDK X5 (D-Robotics Forum)](https://forum-en.d-robotics.cc/t/zero-to-one-the-guide-to-building-a-bipedal-robot-with-the-rdk-x5/484)

| CAD Model (Headless, TB47 CoM Preserved) | Real-World Decoupled Architecture |
| :---: | :---: |
| <img src="assets/robot/robot_cad.jpeg" height="260" alt="Headless biped CAD"/> | <img src="assets/robot/system_architecture.jpeg" height="260" alt="RDK X5 + STM32H7 architecture"/> |

- **Robot**: `SZTU_FSR213Humanoid` (`8.62 kg` in the URDF, `L ≈ 0.31 m`, 10-DoF legs: hip yaw/roll/pitch, knee, ankle pitch).
- **Actuators**: `20 Nm` hip roll/pitch & knee (`kp=15, kd=0.65`), `11 Nm` hip yaw & ankle (`kp=15/13, kd=0.3`).
- **Compute**: High-level **RDK X5** (`50 Hz` ONNX inference) ↔ MAVLink V2 Lite ↔ Low-level **STM32H7** (`500 Hz` CAN + BMI088 IMU).
- **Battery**: DJI TB47D (`600 g`) visual hidden in URDF; physical mass/CoM kept at rear cover `(-0.14, 0, 0.06)`.
- **URDF inertials**: recomputed piece by piece (Damiao catalogue motor masses, aluminium shank plates and hip brackets, carbon thigh and pelvis plates), see [notes (Chinese)](humanoid/upper_body/README.md#原双足-urdf). The checkpoints were trained on the earlier values (`8.92 kg`, `1.0 kg` battery). In MuJoCo `crouch_stand_v1` and `walk_v7` up to `0.4 m/s` behave the same on both; faster than that `walk_v7` falls more often under pushes (`0.7 m/s`: `15/96` instead of `8/96`), so retrain before walking fast.

---

## Full Humanoid (`humanoid/`)

A complete upper body designed on top of the biped above. The load-bearing leg structure and motors are kept; the printed shells are redesigned.

| Front | Back (Twin TB48 Backpack) | Arms & Grippers |
| :---: | :---: | :---: |
| <img src="humanoid/upper_body/docs/render_front_iso.png" height="320" alt="Full humanoid, front view"/> | <img src="humanoid/upper_body/docs/render_back_iso.png" height="320" alt="Full humanoid, back view with two battery packs"/> | <img src="humanoid/upper_body/docs/render_wave.png" height="320" alt="Full humanoid raising its right arm"/> |

- **Size**: `15.2 kg` with two batteries, `779 mm` tall standing straight.
- **DoF**: `21` joints (legs `10`, waist `1`, arms `4×2`, neck `2`) + one gripper motor per hand.
- **Upper-body actuators (Damiao, 24 V)**: `8×` J4310 shoulders & elbows, `4×` J3507 neck & grippers, `1×` J6006 waist.
- **Waist**: RA5008 crossed-roller bearing carries the bending load; cables pass through its `Ø36 mm` bore.
- **Hard stops**: waist, shoulders, elbows and neck, all just outside the software limits.
- **Grippers**: rack and pinion, `0–48 mm` opening, about `22 N` rated force per finger, `0.5 kg` suggested payload per hand.
- **Battery**: `2×` DJI TB48, slide out sideways from the backpack. Do not wire them directly in parallel; use an ideal-diode (OR-ing) board.
- **Leg power & CAN splitter**: own board (`100×50 mm`, 24 V + 3× CAN, EasyEDA project and Gerbers in [`humanoid/electronics/`](humanoid/electronics/leg_power_board/README.md)); passes DRC/ERC, not manufactured or tested yet.
- **Board mounts**: hole patterns of the RDK S100, RDK X5 and DM-MC02 taken from the official drawings.
- **Compute**: RDK S100 behind the chest cover, RDK X5 + RDK stereo camera (GS130WI) in the head.

**Files**: [Fusion `.f3d`](humanoid/upper_body/cad/humanoid_full.f3d) · [STEP](humanoid/upper_body/cad/humanoid_full.step) · [per-part STL](humanoid/upper_body/meshes/parts) · [URDF](humanoid/upper_body/urdf/humanoid.urdf) · [MJCF](humanoid/upper_body/mjcf/humanoid.xml) · [design notes (Chinese)](humanoid/upper_body/README.md)

**`walk_v7` on the full humanoid** (MuJoCo, no retraining, leg gains `×2.3`, stance trim `0.09 rad`, one `30 s` run per case):

| Payload | `STAND` | `FWD 0.4` | `FWD 0.7` | `YAW 0.5` | `SIDE 0.25` | `BACK -0.3` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Empty hands | pass | pass (`vx=+0.24`) | **fell at `2.6 s`** | pass (`wz=+0.50`) | pass (`vy=+0.16`) | pass (`vx=-0.39`) |
| `0.5 kg` per hand | pass | **fell at `5.8 s`** | — | pass (`wz=+0.47`) | — | pass (`vx=-0.20`) |

**Honest status & limitations**:
- **Design only**: not built yet. Checked for interference, joint travel, battery removal and cable paths in CAD; waist strength is a hand calculation, no FEA.
- **Needs retraining**: fast walking and walking with a payload require a policy trained on the new URDF.
- **Knee load**: `8.0 Nm` RMS at `FWD 0.4`, right at the motor's `8 Nm` rating, so watch the temperature on long walks.
- **URDF inertials**: computed from the CAD solids and catalogue motor masses, cross-checked by [`check_urdf.py`](humanoid/upper_body/check_urdf.py). Board, camera, screw and wire masses are estimates; weigh them and edit [`masses.json`](humanoid/upper_body/masses.json).
- **Measure before printing**: the TB48 outline is estimated from the manual drawing. The OR-ing board and DC-DC modules are not chosen yet, so they sit on slotted mounts.
- **No parking stand**: nothing under the pelvis carries the robot when powered off; use a stand or a hoist.

### Full-Humanoid `SuperMimic` Policies (`humanoid/supermimic/`, `15.17 kg`, `19 DoF`)

Trained with **unmodified [`HybridRobotics/supermimic`](https://github.com/HybridRobotics/supermimic)** (`arXiv:2610.28480`) + `mjlab_research` (MuJoCo Warp) on commit `3719843` (`humanoid/supermimic/README.md` has the full ONNX contract, `beyondmimic` per-joint scales, PD gains, and reproduction steps; biped default `walk_v7` above is unchanged).

| `sm_v8` (MuJoCo `1.0×`, **recommended**) | `sm_v8` (FSR213 `lab.usd`, PhysX `4 m` corridor) |
| :---: | :---: |
| <img src="assets/demos/humanoid_full/supermimic_v8_mj_1x.gif" height="240" alt="SuperMimic v8 full humanoid walking in MuJoCo"/> | <img src="assets/demos/humanoid_full/supermimic_v8_lab_1x.gif" height="240" alt="SuperMimic v8 full humanoid walking in scanned FSR213 lab USD"/> |
| [MP4](assets/demos/humanoid_full/supermimic_v8_mj_1x.mp4) · [Waveforms](assets/demos/humanoid_full/supermimic_v8_mj_waveforms.png) | [MP4](assets/demos/humanoid_full/supermimic_v8_lab_1x.mp4) · `fell=False`, `+1.521 m`, `min_pgz=0.982` (`≤10.9°`) |

| Checkpoint (`checkpoints/humanoid_full/`) | Contract (`in → act`) | `L/R` Lift & Knee Span | `STAND` | `FWD_0.4` | `FWD_0.55` | `LEFT_0.25` | `lab.usd` (PhysX) |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **`supermimic_v8_policy_velocity.onnx`** (`26 MiB`, **recommended**) | `633 → 19` (`H=10`, `beyondmimic`) | **`20.2 / 20.9 mm` · `28.2° / 25.7°`** | `3.87 Nm` (`82 N`) | **`+0.396`** (`0.22 s`, `wz∈[-0.32,+0.38]`) | **`+0.414`** (`263 N`, `ankle 7.91 Nm`) | **`+0.232`** (`199 N`, `ankle 2.85 Nm`) | `fell=False`, `+1.521 m`, **`≤10.9°`** |
| `supermimic_v5_policy_velocity.onnx` (`23 MiB`, archived) | `255 → 19` (`H=4`, `flat 0.20`) | asymmetric | **`2.12 Nm`** (`75 N`) | `+0.338` (`0.44 s`) | `+0.436` (`311 N`, `11.0 Nm` cap) | `+0.231` (`202 N`) | `fell=False`, `+1.555 m`, `≤14.5°` *(old `+X` aisle)* |
| `supermimic_v6_policy_velocity.onnx` (`23 MiB`, archived) | `255 → 19` (`H=4`, `flat 0.20`) | strong push DR | `5.32 Nm` (`79 N`) | `+0.442` (`0.28 s`) | `+0.551` (`371 N`, `11.0 Nm` cap) | `+0.228` (`279 N`) | `fell=False`, `+1.367 m`, `≤19.3°` *(old `+X` aisle)* |

<sub>`sm_v8` combines `BeyondMimic` per-joint action scaling (`0.25 * eff / kp`), high-step motion bank (`58–70 mm`), `history_length=10` (from `HoloMotion-2`), mild pushes (`±0.10 m/s`), and PD/mass DR — keeping ankle torque under the `8 Nm` rating even at `FWD_0.55` and cutting PhysX yaw spikes by `36%`. Archived: [v5 MJ MP4](assets/demos/humanoid_full/supermimic_v5_mj_1x.mp4) · [v5 Waveforms](assets/demos/humanoid_full/supermimic_v5_mj_waveforms.png) · [v6 MJ MP4](assets/demos/humanoid_full/supermimic_v6_mj_1x.mp4) · [v6 Waveforms](assets/demos/humanoid_full/supermimic_v6_mj_waveforms.png). Sim-only so far.</sub>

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
├── humanoid/                    # Full humanoid: CAD, STL, URDF, MJCF, checks
│   ├── electronics/             # Leg power & CAN splitter board (EasyEDA)
│   ├── supermimic/              # Official SuperMimic training, retargeting & eval scripts
│   ├── upper_body/              # Models, build scripts, interference & walking checks
│   └── tools/                   # Fusion rebuild, export & assembly pipeline
├── checkpoints/                 # Resumable .pt checkpoints & self-contained .onnx models
│   └── humanoid_full/           # Full-humanoid SuperMimic v8 (rec.) + v5/v6 ONNX policies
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
| **`walk_v7.{pt,onnx}`** *(default flat policy)* | Walking (mild Sim2Real DR) | `41 → 10` | **`0.66 s`** | **`0/624` falls** (lag + bias + `±1.2 cm` bumps), `FWD 0.4` `40.6 W` / `6.1 Nm`, dead-still `cmd=0` |
| `walk_v5_openduck.{pt,onnx}` | Walking (clean baseline) | `41 → 10` | `0.62 s` | `0/144` clean, `20/624` across lag/bias/bump stress suite |
| `walk_v3_baseline.onnx` | Walking (no IK) | `41 → 10` | `0.75 s` | Dead-still `cmd=0`, higher impact (`200–236 N`) |
| `crouch_stand_v1.{pt,onnx}` | Crouch → Stand | `36 → 10` | — | `0/64` falls (25%–100% squat), hip/knee `5.6–8.1 Nm`, `sum Fz=121–160 N` |

### Benchmarks (`v5` vs `v7`, `armature=0.004`, `joint_friction=0.015`, 624 envs total)

Measured on the URDF before its inertials and the J6006 torque limit (`12` → `11 Nm`) were corrected.

| Stress Suite | `v5` (`0.62 s`) | **`v7` (`0.66 s`)** |
| --- | :---: | :---: |
| Plane `lag0_clean` (`144` envs) | `0/144` · `FWD 0.4` `74.4 W` · `PUSH_STAND 158.9 N` | **`0/144` · `40.6 W` (`-45%`) · `96.5 N`** |
| Plane `lag20_clean` (`144` envs) | `0/144` · `BACK 503.2 N` | **`0/144` · `BACK 115.6 N`** |
| Plane `lag20_bias` (`±0.025 rad`, `±0.03` IMU) | `4/144` · `PUSH_STAND 504.6 N` (`1/16`) | **`0/144` · `141.0 N` (`0/16`) · `STAND 0/0/0`** |
| Rough `±1.2 cm` Bumps `lag0` (`96` envs) | `16/96` (`PUSH_WALK` fell `16/16`) | **`0/96` (`277 N`, `60.2 W`)** |
| Rough `±1.2 cm` Bumps `lag20` (`96` envs) | `0/96` (`176 rpm`, `120.1 W`, chatter `11.56/s`) | **`0/96` (`91 rpm`, `60.1 W`, crisp `6.28/s`)** |
| **Total Falls** | `20 / 624` | **`0 / 624`** |

### MuJoCo Zero-Shot Cross-Engine (`walk_v7`, `cycle=0.66 s`, `armature=0.005`, `fell=False`)

| `STAND` | `FWD 0.4` | `FWD 0.7` | `YAW 0.5` | `SIDE LEFT 0.25` | `BACK -0.3` | `STOP` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `+0.001 / -0.001 / +0.001` | `vx=+0.446`, `174 N` | `vx=+0.648` | `wz=+0.548` | `vx=+0.011, vy=+0.200` | `vx=-0.322` | `0 / +0.002 / -0.003` |

---

## Observation & Action Interface (`50 Hz`, `dt=0.005`, `decimation=4`)

- **Locomotion Actor (`41`)**: `ang_vel*0.25 (3)`, `proj_grav (3)`, `[cmd_xy*2.0, cmd_wz*0.25] (3)`, `dof_pos_rel (10)`, `dof_vel*0.05 (10)`, `last_action (10)`, `[sin(2πφ), cos(2πφ)] (2)`.
- **Crouch-to-Stand Actor (`36`)**: same without `cmd (3)` and `gait_clock (2)`.
- **Joint Order (`10`)**: `J_L0, J_L1, J_L2, J_L3, J_L4_ankle, J_R0, J_R1, J_R2, J_R3, J_R4_ankle`.
- **Targets**: `default_joint_pos + action_scale * action` (`action_scale=0.25` for walking, `0.40` for crouch-to-stand).
- **Gait Cycle**: `biped_rl/robots/biped.py` matches **`walk_v7`** verbatim (`gait_cycle_time_s=0.66`, `gait_stance_overlap=0.26`, mild DR + `35%` `20 ms` action lag, zero static bias). Deploy `walk_v5_openduck.onnx` with `gait_cycle_time_s=0.62`.

---

## License

This repository is released under the [MIT License](LICENSE).

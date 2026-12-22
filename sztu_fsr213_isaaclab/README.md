# SZTU_FSR213Humanoid — Isaac Lab 3.0 + `rsl_rl`

Headless 10-DoF bipedal robot (`8.92 kg`, `L=0.31 m`, TB47 rear-cover battery visual hidden with CoM preserved at `(-0.14, 0, 0.06)`) migrated to **Isaac Sim 6.2 + Isaac Lab 3.0 + official `rsl_rl` (`OnPolicyRunner`)**.

## Included Checkpoints (`exported/`)

All `.pt` files contain the full resumable `rsl_rl` state (`actor_state_dict`, `critic_state_dict`, `optimizer_state_dict`, `iter`, `infos`). All `.onnx` files are single-file self-contained graphs with `EmpiricalNormalization` baked in (`dynamo=False`).

| Model | Task | Obs → Act | Gait Cycle | Eval Highlights |
| --- | --- | :---: | :---: | --- |
| `SZTU_FSR213Humanoid_v5_graceful_openduck.{pt,onnx}` | Velocity tracking (Open Duck IK imitation) | `41 → 10` | **`0.62 s`** | `0/144` falls, dead-still at `cmd=0`, `WALK_FWD_0.4` `fz_pk=138.6 N` / `tau_pk=8.6 Nm`, `WALK_BACK_-0.3` `fz_pk=84.9 N` |
| `SZTU_FSR213Humanoid_v3_balanced.onnx` | Velocity tracking baseline | `41 → 10` | `0.75 s` | Dead-still at `cmd=0`, higher landing force (`200–236 N`) |
| `SZTU_FSR213Humanoid_crouch_stand_v1.{pt,onnx}` | Hardware-safe two-foot crouch → stand | `36 → 10` | — | `0/64` falls across 25%–100% squat depths, hip/knee `tau_pk=5.6–8.1 Nm`, `sum Fz=121–160 N` |

> **Note**: `sztu_fsr213_cfg.py` and `sztu_fsr213_env.py` currently hold the latest `v6_sim2real` training config (`gait_cycle_time_s=0.82`, `0–20 ms` latency DR, mass/CoM/kp/kd/armature/friction DR, encoder/IMU bias, `12 Nm` ankle protection margin). When deploying `v5_graceful_openduck.onnx`, run the gait clock at `0.62 s`. When resuming `v5_graceful_openduck.pt`, note that the `v6` reward/DR terms differ slightly from `v5`.

## Quickstart (Isaac Lab 3.0)

```bash
export OMNI_KIT_ACCEPT_EULA=YES

# Train locomotion from scratch (GPU 0, 4096 envs)
python sztu_fsr213_isaaclab/train_rsl_rl.py \
  --num_envs 4096 --max_iterations 3000 --run_name my_walk

# Resume locomotion from a .pt checkpoint
python sztu_fsr213_isaaclab/train_rsl_rl.py \
  --num_envs 4096 --max_iterations 1000 \
  --resume sztu_fsr213_isaaclab/exported/SZTU_FSR213Humanoid_v5_graceful_openduck.pt \
  --run_name resume_walk

# Train or resume hardware-safe two-foot crouch-to-stand
python sztu_fsr213_isaaclab/train_crouch_stand.py \
  --num_envs 4096 --max_iterations 800 \
  --resume sztu_fsr213_isaaclab/exported/SZTU_FSR213Humanoid_crouch_stand_v1.pt \
  --run_name resume_crouch
```

## Observation & Action Layout (`50 Hz`, `dt=0.005`, `decimation=4`)

- **Locomotion Actor (`41`)**: `ang_vel*0.25 (3)`, `proj_grav (3)`, `[cmd_xy*2.0, cmd_wz*0.25] (3)`, `dof_pos_rel (10)`, `dof_vel*0.05 (10)`, `last_action (10)`, `[sin(2πφ), cos(2πφ)] (2)`.
- **Crouch-to-Stand Actor (`36`)**: same without `cmd (3)` and `gait_clock (2)`.
- **Joint Order (`10`)**: `J_L0, J_L1, J_L2, J_L3, J_L4_ankle, J_R0, J_R1, J_R2, J_R3, J_R4_ankle`.
- **Targets**: `default_joint_pos + action_scale * action` (`action_scale=0.25` for walking, `0.40` for crouch-to-stand).

# Full-Humanoid Locomotion — Official `SuperMimic` (`15.17 kg`, `19 DoF`)

Whole-body upright locomotion policies for **`SZTU_FSR213Humanoid_Full`** (commit `3719843`, `15.17 kg`, 19 controlled body DoFs, reverse-knee/digitigrade legs `J_L3 ∈ [-2.35, 0.00]`, no ankle roll) trained with **unmodified [`HybridRobotics/supermimic`](https://github.com/HybridRobotics/supermimic)** (`arXiv:2610.28480`) on `mjlab_research` (MuJoCo Warp).

Two self-contained ONNX velocity-tracking policies are archived in [`checkpoints/humanoid_full/`](../../checkpoints/humanoid_full/):

| Checkpoint | Role | Training Config | Key Highlights |
| :--- | :--- | :--- | :--- |
| **`supermimic_v5_policy_velocity.onnx`** (`24 MB`) | **Recommended daily walk** | `motions_v5_clean` (30 clips, LAFAN1 mirrored + biomech + `s2w`), `28.27M` steps (`70/70`), `action_rate_l2=-0.35`, `history_length=4` | Lowest stand load (**`2.12 Nm`** knee, **`1.11 Nm`** ankle), `0.44 s` takeoff, `LEFT` `202 N / 3.20 Nm`, `BACK` `-0.306 / 239 N`, **`lab.usd` `+1.555 m`, `fell=False`, `min_pgz=0.968`** |
| **`supermimic_v6_policy_velocity.onnx`** (`24 MB`) | **Robust DR + push-resistant** | Same motion bank + `push_robot` (`2–4 s`, `±0.25 m/s`, `±0.30 rad/s`), `pd_gains ×[0.85, 1.15]`, `body_mass ×[0.92, 1.08]`, `foot_friction [0.35, 1.25]`, `action_rate_l2=-0.40`, `vx ≤ 0.45` | Fastest takeoff (**`0.28 s`**), near-zero mean yaw drift across all translations (`wz ∈ [-0.034, -0.025]`), symmetric L/R arm swing & landings, **`lab.usd` `+1.367 m`, `fell=False`, `min_pgz=0.944`** (braced against cardboard box without falling). Trade-off: stiffer stand (`5.32 Nm`) & heavier `FWD_0.55` impact (`370.7 N`). |

## Verified Results (`3719843` / `15.17 kg`, `1.0×` Real-Time)

| Segment | `sm_v5` (MuJoCo `1.0×`) | `sm_v6` (MuJoCo `1.0×`) |
| :--- | :--- | :--- |
| `STAND` | `vx=-0.001` / `FzPk=75.1 N` / `kneeRMS=2.12 Nm` / `anklePk=1.11 Nm` | `vx=+0.000` / `FzPk=79.2 N` / `kneeRMS=5.32 Nm` / `anklePk=4.82 Nm` |
| `FWD_0.4` | `vx=+0.338` (`takeoff=0.44 s`, `wz=+0.005`) / `283.4 N` / `5.06 Nm` | `vx=+0.442` (`takeoff=0.28 s`, `wz=-0.028`) / `327.6 N` / `3.84 Nm` |
| `FWD_0.55` | `vx=+0.436` (`wz=+0.099`) / `311.0 N` / `5.62 Nm` (`anklePk=11.0`) | `vx=+0.551` (`wz=-0.033`) / `370.7 N` / `4.33 Nm` (`anklePk=11.0`) |
| `YAW_0.5` | `wz=+0.583` / `153.0 N` / `3.23 Nm` | `wz=+0.436` / `176.0 N` / `3.82 Nm` |
| `LEFT_0.25` | `vy=+0.231` / `202.3 N` / `5.22 Nm` (`anklePk=3.20`) | `vy=+0.228` / `278.5 N` / `4.07 Nm` (`anklePk=3.52`) |
| `BACK_-0.3` | `vx=-0.306` / `238.8 N` / `5.60 Nm` (`anklePk=5.70`) | `vx=-0.308` / `295.0 N` / `5.96 Nm` (`anklePk=3.49`) |
| `STOP` | `vx=+0.003` / `78.9 N` / `2.60 Nm` (`anklePk=1.60`) | `vx=+0.005` / `83.8 N` / `3.42 Nm` (`anklePk=2.66`) |
| `lab.usd` (PhysX) | `fell=False`, **`+1.555 m`**, `min_z=0.318 m`, `min_pgz=0.968` (`≤14.5°`) | `fell=False`, **`+1.367 m`**, `min_z=0.324 m`, `min_pgz=0.944` (`≤19.3°`) |

### Known Limitations (Honest Notes)
- **`FWD_0.55` ankle peak** hits the `11.0 Nm` effort cap on both `v5` and `v6`; keep everyday commands within **`vx ∈ [-0.30, 0.40] m/s`**.
- **Lateral/yaw drift in PhysX**: both `v5` and `v6` drifted right (`dy = -0.26..-0.33 m`) in the scanned lab aisle (`v5` turned slightly sideways before the black chair; `v6` grazed the cardboard box while staying upright). For straighter heading in real deployments, close an outer IMU yaw / vision heading loop into `cmd_wz`.
- **Sim-only so far**: evaluated in MuJoCo `1.0×` and Isaac Lab PhysX `lab.usd`, not yet tested on physical hardware (RDK S100 CPU easily runs the `24 MB` FP32 MLP ONNX at `50 Hz`).

## ONNX Inference Contract (`50 Hz`, `dt=0.005`, `decimation=4`)

- **Input `obs[1, 255]` (`history_length=4`, term-major, unscaled physical units)**:
  `[projected_gravity_b × 4, ang_vel_b × 4, (joint_pos - DEFAULT_Q) × 4, joint_vel × 4, last_action × 4, cmd_vx_vy_wz(3)]`
- **Output `action[1, 19]`**: **do NOT clip to `[-2.0, 2.0]`** (normal walking reaches `[-2.40, 2.42]`; clipping cuts recovery torque and causes spin-outs in PhysX).
- **Joint target**: `q_target = DEFAULT_Q + 0.20 * action`
- **Upright `DEFAULT_Q` (`knee=-0.45 rad`, `base_h=0.336 m`, static knee torque `2.30 Nm/leg`)**:
  ```python
  [0.0, 0.05, 0.31, -0.45, -0.14,   # L: hip_yaw, hip_roll, hip_pitch, knee, ankle
   0.0, -0.05, -0.31, 0.45, 0.14,   # R: hip_yaw, hip_roll, hip_pitch, knee, ankle
   0.0,                             # waist_yaw
   0.0, 0.22, 0.0, 0.65,            # L: shoulder_pitch/roll/yaw, elbow
   0.0, 0.22, 0.0, 0.65]            # R: shoulder_pitch/roll/yaw, elbow
  ```
- **PD gains** (`sztu_constants.py`): hip yaw `(24, 1.1, 11 Nm)`, hip roll/pitch & knee `(28, 2.1, 20 Nm)`, ankle `(22, 1.1, 11 Nm)`, waist `(30, 1.8, 11 Nm)`, shoulder `(18, 0.7, 7 Nm)`, elbow `(14, 0.5, 7 Nm)`.

## Files

- `build_sztu_mjcf.py` — Converts `humanoid_train.urdf` (`3719843`, `15.1712 kg`) into `humanoid_supermimic.xml` with flat box soles & pelvis IMU sensors.
- `sztu_constants.py` — `mjlab` entity, upright `HOME_KEYFRAME`, Damiao actuator configs & collision setup.
- `retarget_lafan1_to_sztu.py` — Digitigrade 2-link IK retargeter from `LAFAN1` G1 CSVs + exact L↔R XZ-plane mirror (`0.359 mm` FK sym err).
- `build_motions_v5.py` — Generates harmonized `motions_v5_clean/` (`0.80×` calmer LAFAN1 cadence, `±0.025 rad` flat-sole landing, `0.20 s` lead/tail, `4×` stand-to-walk transitions).
- `train_sztu_supermimic.py` — Clean wrapper around unmodified `SuperMimicRunner` (`--action-rate-w`, `--robust`, `--vx-max`).
- `render_supermimic_mujoco_1x.py` — `1.0×` MuJoCo 7-segment evaluator, directional checkerboard renderer, waveforms & takeoff-latency metrics.
- `eval_in_lab_usd.py` — Cross-engine Isaac Lab PhysX evaluator inside scanned `lab.usd` (`|pg_z|<0.75 or z<0.22` fall check, unclipped `supermimic_vel`).

## Reproduce (`supermimic_official` venv, Python 3.13)

```bash
# 1. Build MJCF & harmonized motion bank (requires LAFAN1 CSVs in lafan1_raw/)
python build_sztu_mjcf.py
python build_motions_v5.py

# 2. Train v5 (quiet daily walk, ~13 min on 1 GPU)
python train_sztu_supermimic.py --motion-dir motions_v5_clean \
  --num-envs 4096 --max-iterations 7000 --save-interval 1400 --log-interval 100 \
  --replay-ratio 16 --vel-slot 0.55 --history-length 4 \
  --action-rate-w -0.35 --run-name sztu_supermimic_v5 --device cuda:0

# 3. Train v6 (push_robot + PD/mass DR + vx<=0.45, ~19 min on 1 GPU)
python train_sztu_supermimic.py --motion-dir motions_v5_clean \
  --num-envs 4096 --max-iterations 7000 --save-interval 1400 --log-interval 100 \
  --replay-ratio 16 --vel-slot 0.55 --history-length 4 \
  --action-rate-w -0.40 --robust --vx-max 0.45 \
  --run-name sztu_supermimic_v6 --device cuda:0

# 4. Evaluate in MuJoCo 1.0x (requires onnxruntime + mujoco)
python render_supermimic_mujoco_1x.py \
  --onnx ../../checkpoints/humanoid_full/supermimic_v5_policy_velocity.onnx \
  --tag sztu_supermimic_v5 --out-dir /tmp/eval_sm5_mj
```

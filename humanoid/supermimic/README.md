# Full-Humanoid Locomotion — Official `SuperMimic` (`15.17 kg`, `19 DoF`)

Whole-body upright locomotion policies for **`SZTU_FSR213Humanoid_Full`** (commit `3719843`, `15.17 kg`, 19 controlled body DoFs, reverse-knee/digitigrade legs `J_L3 ∈ [-2.35, 0.00]`, no ankle roll) trained with **unmodified [`HybridRobotics/supermimic`](https://github.com/HybridRobotics/supermimic)** (`arXiv:2610.28480`) on `mjlab_research` (MuJoCo Warp).

Three self-contained ONNX velocity-tracking policies are archived in [`checkpoints/humanoid_full/`](../../checkpoints/humanoid_full/):

| Checkpoint | Contract (`obs → act`) | Action Scale | Key Highlights |
| :--- | :---: | :---: | :--- |
| **`supermimic_v8_policy_velocity.onnx`** (`26 MiB`, **recommended**) | `633 → 19` (`H=10`) | **`beyondmimic`** | Symmetric foot lift (**`20.2 / 20.9 mm`**) & knee span (**`28.2° / 25.7°`**), `FWD_0.4` `+0.396` (`0.22 s`, `wz∈[-0.32,+0.38]`), `FWD_0.55` `263 N / ankle 7.91 Nm` (**under `8 Nm` rated**), `LEFT` `199 N / 2.85 Nm`, **`lab.usd` `fell=False`, `+1.521 m`, `min_pgz=0.982` (`≤10.9°`)**, PhysX `wz` spikes cut `36%`. |
| `supermimic_v5_policy_velocity.onnx` (`23 MiB`, archived) | `255 → 19` (`H=4`) | `flat 0.20` | Lowest stand torque (`2.12 Nm`), but hits `11.0 Nm` ankle cap at `FWD_0.55`. |
| `supermimic_v6_policy_velocity.onnx` (`23 MiB`, archived) | `255 → 19` (`H=4`) | `flat 0.20` | Strong `push_robot` DR (`0.28 s` takeoff), stiffer stand (`5.32 Nm`) & `371 N` impact. |

## Verified Results (`sm_v8`, `3719843` / `15.17 kg`, `1.0×` Real-Time)

| Segment | `sm_v8` (MuJoCo `1.0×`) |
| :--- | :--- |
| `STAND` | `vx=-0.005` / `FzPk=81.9 N` / `kneeRMS=3.87 Nm` / `anklePk=2.96 Nm` |
| `FWD_0.4` | `vx=+0.396` (`takeoff=0.22 s`, `wz=+0.014`, `wz∈[-0.32,+0.38]`) / `288.2 N` / `5.55 Nm` / `anklePk=8.43 Nm` |
| `FWD_0.55` | `vx=+0.414` (`wz=+0.013`) / `262.6 N` / `5.49 Nm` / **`anklePk=7.91 Nm`** |
| `YAW_0.5` | `wz=+0.542` / `154.8 N` / `5.50 Nm` / `anklePk=3.71 Nm` |
| `LEFT_0.25` | `vy=+0.232` (`vx=+0.004`) / `199.3 N` / `6.10 Nm` / `anklePk=2.85 Nm` |
| `BACK_-0.3` | `vx=-0.272` (`wz=+0.018`) / `259.0 N` / `6.77 Nm` / `anklePk=5.21 Nm` |
| `STOP` | `vx=-0.001` / `81.9 N` / `3.61 Nm` / `anklePk=2.36 Nm` |
| `lab.usd` (PhysX `4 m` corridor) | `fell=False`, **`+1.521 m`**, `mean_vx=+0.205 m/s`, `min_z=0.312 m`, **`min_pgz=0.982` (`≤10.9°`)**, `wz∈[-1.58,+1.64]`, `dy=+0.383 m` |

### Honest Notes & Known Limitations
- **Cross-engine speed & drift**: in PhysX `lab.usd`, `sm_v8` runs slower than MuJoCo (`+0.205` vs `+0.396 m/s`) and drifts gently left (`dy=+0.383 m` over `1.52 m`). Close an outer IMU yaw / vision heading loop into `cmd_wz` on real hardware.
- **Sim-only so far**: evaluated in MuJoCo `1.0×` and Isaac Lab PhysX `lab.usd`, not yet tested on physical hardware.
- **Comparison note**: native Isaac Lab PhysX `PPO v4` (`245.8M` steps, same `knee=-0.45` + `beyondmimic` scales) converged to a timid stand-in-place minimum (`+0.125 m` in `lab.usd`, `vx=-0.043` in MuJoCo), whereas `SuperMimic v8` achieved full symmetric locomotion in `28.3M` steps (`1/9` samples, `21 min` on 1 GPU).

## ONNX Inference Contract (`50 Hz`, `dt=0.005`, `decimation=4`)

- **Input `obs[1, 3 + 63*H]`** (`term-major`, unscaled physical units; **`H=10` → `633` for `v8`**, `H=4` → `255` for `v5/v6`):
  `[projected_gravity_b × H, ang_vel_b × H, (joint_pos - DEFAULT_Q) × H, joint_vel × H, last_action × H, cmd_vx_vy_wz(3)]`
- **Output `action[1, 19]`**: **do NOT clip to `[-2.0, 2.0]`** (normal walking uses larger raw actions; clipping cuts recovery torque).
- **Joint target**: `q_target = DEFAULT_Q + action_scale * action`
  - **`beyondmimic` scale (`v8`, `0.25 * effort_limit / stiffness`)**:
    ```python
    [0.115, 0.179, 0.179, 0.179, 0.125,   # L: hip_yaw, hip_roll, hip_pitch, knee, ankle
     0.115, 0.179, 0.179, 0.179, 0.125,   # R: hip_yaw, hip_roll, hip_pitch, knee, ankle
     0.092,                               # waist_yaw
     0.097, 0.097, 0.097, 0.125,          # L: shoulder_pitch/roll/yaw, elbow
     0.097, 0.097, 0.097, 0.125]          # R: shoulder_pitch/roll/yaw, elbow
    ```
  - **`flat` scale (`v5/v6`)**: `0.20` on all 19 joints.
- **Upright `DEFAULT_Q` (`knee=-0.45 rad`, `base_h=0.336 m`, static knee torque `2.30 Nm/leg`)**:
  ```python
  [0.0, 0.05, 0.31, -0.45, -0.14,
   0.0, -0.05, -0.31, 0.45, 0.14,
   0.0,
   0.0, 0.22, 0.0, 0.65,
   0.0, 0.22, 0.0, 0.65]
  ```
- **PD gains** (`sztu_constants.py`): hip yaw `(24, 1.1, 11 Nm)`, hip roll/pitch & knee `(28, 2.1, 20 Nm)`, ankle `(22, 1.1, 11 Nm)`, waist `(30, 1.8, 11 Nm)`, shoulder `(18, 0.7, 7 Nm)`, elbow `(14, 0.5, 7 Nm)`.

## Files

- `build_sztu_mjcf.py` — Converts `humanoid_train.urdf` (`3719843`, `15.1712 kg`) into `humanoid_supermimic.xml` with flat box soles & pelvis IMU sensors.
- `sztu_constants.py` — `mjlab` entity, upright `HOME_KEYFRAME`, `SZTU_ACTION_SCALE_BEYONDMIMIC`, Damiao actuator configs & collision setup.
- `retarget_lafan1_to_sztu.py` — Digitigrade 2-link IK retargeter from `LAFAN1` G1 CSVs + exact L↔R XZ-plane mirror (`0.359 mm` FK sym err).
- `build_motions_v5.py` / `build_motions_v8.py` — Harmonized motion banks (`v8` raises `bio` lift to `55 mm` / `57.8 mm` actual, `LAFAN1` `1.45×` swing lift `69–70 mm`, drops out-of-range yaw clips).
- `train_sztu_supermimic.py` — Clean wrapper around unmodified `SuperMimicRunner` (`--action-scale-mode`, `--push-level`, `--action-rate-w`, `--robust`, `--vx-max`).
- `render_supermimic_mujoco_1x.py` — `1.0×` MuJoCo 7-segment evaluator, directional checkerboard renderer, waveforms & takeoff-latency metrics.
- `eval_in_lab_usd.py` — Fixed cross-engine Isaac Lab PhysX evaluator inside scanned `lab.usd` (`xyzw` quat, `sf=1.0/df=0.9` foot material, `contact_offset=2 mm`, `solver 8/1`, strict `|pg_z|<0.75 or z<0.22` fall check, unclipped `supermimic_vel`).

## Reproduce (`supermimic_official` venv, Python 3.13)

```bash
python build_sztu_mjcf.py
python build_motions_v8.py

# Train v8 (recommended: highstep 58-70 mm + H=10 + BeyondMimic + mild push, ~21 min on 1 GPU)
python train_sztu_supermimic.py --motion-dir motions_v8_highstep \
  --num-envs 4096 --max-iterations 7000 --save-interval 1400 --log-interval 100 \
  --replay-ratio 16 --vel-slot 0.55 --history-length 10 \
  --action-scale-mode beyondmimic --action-rate-w -0.25 \
  --robust --push-level mild --vx-max 0.45 \
  --run-name sztu_supermimic_v8 --device cuda:0

# Evaluate in MuJoCo 1.0x
python render_supermimic_mujoco_1x.py \
  --onnx ../../checkpoints/humanoid_full/supermimic_v8_policy_velocity.onnx \
  --action-scale-mode beyondmimic --tag sztu_supermimic_v8 --out-dir /tmp/eval_sm8_mj
```

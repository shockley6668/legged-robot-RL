"""Official Isaac Lab 3.0 + rsl_rl (OnPolicyRunner) training for SZTU_FSR213Humanoid."""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SZTU_FSR213Humanoid rsl_rl PPO training")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_iterations", type=int, default=500)
parser.add_argument("--num_steps_per_env", type=int, default=24)
parser.add_argument("--experiment_name", type=str, default="sztu_fsr213_humanoid")
parser.add_argument("--run_name", type=str, default="rsl_rl_ppo")
parser.add_argument("--resume", type=str, default="", help="Path to .pt checkpoint to resume training")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no_export_onnx", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sztu_fsr213_isaaclab.sztu_fsr213_cfg import SZTU_FSR213HumanoidEnvCfg
from sztu_fsr213_isaaclab.sztu_fsr213_env import SZTU_FSR213HumanoidEnv


@configclass
class SZTU_FSR213HumanoidPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 500
    save_interval = 200
    experiment_name = "sztu_fsr213_humanoid"
    run_name = "rsl_rl_ppo"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.8),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.004,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


def main():
    env_cfg = SZTU_FSR213HumanoidEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed

    agent_cfg = SZTU_FSR213HumanoidPPORunnerCfg()
    agent_cfg.seed = args_cli.seed
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.num_steps_per_env = args_cli.num_steps_per_env
    agent_cfg.experiment_name = args_cli.experiment_name
    agent_cfg.run_name = args_cli.run_name
    agent_cfg.device = args_cli.device

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = os.path.join(
        log_root, f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{agent_cfg.run_name}"
    )
    os.makedirs(log_dir, exist_ok=True)
    print(f"[INFO] Logging run to: {log_dir}", flush=True)

    raw_env = SZTU_FSR213HumanoidEnv(cfg=env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=env_cfg.clip_actions)

    train_cfg = agent_cfg.to_dict()
    _allowed = {"class_name", "hidden_dims", "activation", "obs_normalization", "distribution_cfg"}
    for _k in ("actor", "critic"):
        if isinstance(train_cfg.get(_k), dict):
            train_cfg[_k] = {k: v for k, v in train_cfg[_k].items() if k in _allowed}

    runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device=agent_cfg.device)
    if args_cli.resume:
        ckpt_path = os.path.abspath(args_cli.resume)
        print(f"[INFO] Resuming from checkpoint: {ckpt_path}", flush=True)
        runner.load(ckpt_path)
    t0 = time.time()
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    elapsed = time.time() - t0
    total_steps = args_cli.num_envs * args_cli.num_steps_per_env * args_cli.max_iterations
    print(
        f"[DONE] rsl_rl PPO finished {args_cli.max_iterations} iters "
        f"({total_steps/1e6:.2f}M steps) in {elapsed:.1f}s ({total_steps/max(elapsed,1e-3):,.0f} SPS)",
        flush=True,
    )

    if not args_cli.no_export_onnx:
        export_dir = os.path.join(log_dir, "exported")
        os.makedirs(export_dir, exist_ok=True)
        onnx_path = os.path.join(export_dir, "SZTU_FSR213Humanoid.onnx")
        try:
            onnx_model = runner.alg.get_policy().as_onnx(verbose=False)
            onnx_model.to("cpu")
            onnx_model.eval()
            dummy_inputs = onnx_model.get_dummy_inputs()
            # Export a single self-contained ONNX file (avoid PyTorch 2.11 dynamo external .data sidecar)
            torch.onnx.export(
                onnx_model,
                dummy_inputs,
                onnx_path,
                export_params=True,
                opset_version=17,
                input_names=onnx_model.input_names,
                output_names=onnx_model.output_names,
                dynamo=False,
            )
            # Clean up any leftover sidecar file if directory was reused
            sidecar = onnx_path + ".data"
            if os.path.exists(sidecar):
                os.remove(sidecar)
            print(f"[EXPORT] Saved self-contained ONNX to {onnx_path}", flush=True)
        except Exception as e:
            print(f"[WARN] Direct ONNX export failed ({e}), falling back to runner.export_policy_to_onnx", flush=True)
            try:
                runner.export_policy_to_onnx(export_dir, filename="SZTU_FSR213Humanoid.onnx")
                print(f"[EXPORT] Saved ONNX to {onnx_path}", flush=True)
            except Exception as e2:
                print(f"[WARN] ONNX export failed: {e2}", flush=True)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()

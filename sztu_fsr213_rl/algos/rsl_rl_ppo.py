"""Official Isaac Lab 3.0 + rsl_rl PPO baseline (gait clock, no IK imitation)."""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime

from ..registry import register_algo


def _run_loco_rsl_rl(args, extra_argv: list[str], *, use_imitation: bool, label: str) -> None:
    from isaaclab.app import AppLauncher

    sub = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(sub)
    launcher_args = sub.parse_args(extra_argv)
    app_launcher = AppLauncher(launcher_args)
    simulation_app = app_launcher.app

    from rsl_rl.runners import OnPolicyRunner
    from isaaclab.utils import configclass
    from isaaclab_rl.rsl_rl import (
        RslRlMLPModelCfg,
        RslRlOnPolicyRunnerCfg,
        RslRlPpoAlgorithmCfg,
        RslRlVecEnvWrapper,
    )

    from ..envs.velocity_env import SZTU_FSR213HumanoidEnv
    from ..robots.sztu_fsr213 import SZTU_FSR213HumanoidEnvCfg
    from ..utils.export_onnx import export_rsl_rl_onnx

    @configclass
    class RunnerCfg(RslRlOnPolicyRunnerCfg):
        num_steps_per_env = args.num_steps_per_env
        max_iterations = args.max_iterations
        save_interval = 200
        experiment_name = args.experiment_name
        run_name = args.run_name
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

    env_cfg = SZTU_FSR213HumanoidEnvCfg()
    env_cfg.use_imitation = use_imitation
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = launcher_args.device
    env_cfg.seed = args.seed

    agent_cfg = RunnerCfg()
    agent_cfg.seed = args.seed
    agent_cfg.device = launcher_args.device

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = os.path.join(log_root, f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{agent_cfg.run_name}")
    os.makedirs(log_dir, exist_ok=True)
    print(f"[INFO] Logging {label} run to: {log_dir}", flush=True)

    raw_env = SZTU_FSR213HumanoidEnv(cfg=env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=env_cfg.clip_actions)

    train_cfg = agent_cfg.to_dict()
    allowed = {"class_name", "hidden_dims", "activation", "obs_normalization", "distribution_cfg"}
    for key in ("actor", "critic"):
        if isinstance(train_cfg.get(key), dict):
            train_cfg[key] = {k: v for k, v in train_cfg[key].items() if k in allowed}

    runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device=agent_cfg.device)
    if args.resume:
        ckpt_path = os.path.abspath(args.resume)
        print(f"[INFO] Resuming from checkpoint: {ckpt_path}", flush=True)
        runner.load(ckpt_path)

    t0 = time.time()
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    elapsed = time.time() - t0
    total_steps = args.num_envs * args.num_steps_per_env * args.max_iterations
    print(
        f"[DONE] {label} finished {args.max_iterations} iters "
        f"({total_steps/1e6:.2f}M steps) in {elapsed:.1f}s ({total_steps/max(elapsed,1e-3):,.0f} SPS)",
        flush=True,
    )

    if not args.no_export_onnx:
        export_rsl_rl_onnx(runner, os.path.join(log_dir, "exported"), "SZTU_FSR213Humanoid.onnx")

    env.close()
    simulation_app.close()


@register_algo(
    "rsl_rl_ppo",
    description="Official rsl_rl PPO locomotion baseline with gait clock (no IK imitation)",
    backend="Isaac Lab 3.0 + rsl_rl",
    obs_dim=41,
    act_dim=10,
    default_iters=3000,
    default_experiment="sztu_fsr213_humanoid",
)
def run_rsl_rl_ppo(args, extra_argv: list[str]) -> None:
    _run_loco_rsl_rl(args, extra_argv, use_imitation=False, label="rsl_rl_ppo")

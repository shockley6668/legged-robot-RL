"""Train SZTU_FSR213Humanoid with SuperMimic-style Differentiable World Model + BPTT."""

from __future__ import annotations

import argparse
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SZTU_FSR213Humanoid SuperMimic (WM+BPTT) training")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--iterations", type=int, default=200)
parser.add_argument("--collect_steps", type=int, default=8)
parser.add_argument("--wm_updates", type=int, default=16)
parser.add_argument("--policy_updates", type=int, default=8)
parser.add_argument("--batch_size", type=int, default=1024)
parser.add_argument("--imag_horizon", type=int, default=12)
parser.add_argument("--save_dir", type=str, default="logs/sztu_fsr213_supermimic")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sztu_fsr213_isaaclab.sztu_fsr213_cfg import SZTU_FSR213HumanoidEnvCfg
from sztu_fsr213_isaaclab.sztu_fsr213_env import SZTU_FSR213HumanoidEnv
from sztu_fsr213_isaaclab.supermimic_wm import SuperMimicTrainer


def main():
    os.makedirs(args_cli.save_dir, exist_ok=True)
    env_cfg = SZTU_FSR213HumanoidEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env = SZTU_FSR213HumanoidEnv(cfg=env_cfg)

    device = torch.device(env.device)
    trainer = SuperMimicTrainer(
        env_cfg=env_cfg,
        num_envs=args_cli.num_envs,
        device=device,
        imag_horizon=args_cli.imag_horizon,
    )

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    wm_state = env.extras["wm_state"].clone()
    cmd = env.extras["commands"].clone()
    gait_phase = env.gait_phase.clone()
    last_action = torch.zeros(args_cli.num_envs, env_cfg.action_space, device=device)

    total_env_steps = 0
    t0 = time.time()

    for it in range(1, args_cli.iterations + 1):
        # Horizon curriculum: H=4 (standing warmup) -> H=8 -> H=12 (dynamic tracking)
        if it <= 200:
            trainer.imag_horizon = min(4, args_cli.imag_horizon)
        elif it <= 500:
            trainer.imag_horizon = min(8, args_cli.imag_horizon)
        else:
            trainer.imag_horizon = args_cli.imag_horizon

        ep_rews = []
        ep_dones = 0
        for _ in range(args_cli.collect_steps):
            with torch.no_grad():
                action, _ = trainer.policy.act_sample(obs)
                action_clipped = torch.clamp(action, -env_cfg.clip_actions, env_cfg.clip_actions)
            obs_dict, rew, terminated, truncated, _ = env.step(action_clipped)
            done = terminated | truncated
            next_state = env.extras["wm_state"].clone()

            trainer.buffer.add(
                wm_state, action_clipped, last_action, cmd, next_state, done, gait_phase=gait_phase
            )
            trainer.wm.state_norm.update(wm_state)
            trainer.wm.delta_norm.update(next_state - wm_state)

            obs = obs_dict["policy"]
            wm_state = next_state
            cmd = env.extras["commands"].clone()
            gait_phase = env.gait_phase.clone()
            last_action = torch.where(done.unsqueeze(-1), torch.zeros_like(action_clipped), action_clipped)

            ep_rews.append(rew.mean().item())
            ep_dones += int(done.sum().item())
            total_env_steps += args_cli.num_envs

        wm_stats = trainer.update_world_model(
            num_updates=args_cli.wm_updates, batch_size=args_cli.batch_size
        )
        # Warm up WM for first 5 iterations before BPTT policy updates
        if it > 5:
            pi_stats = trainer.update_policy_bptt(
                num_updates=args_cli.policy_updates, batch_size=args_cli.batch_size
            )
        else:
            pi_stats = {"actor_return": 0.0, "critic_loss": 0.0}

        if it == 1 or it % 20 == 0 or it == args_cli.iterations:
            elapsed = time.time() - t0
            sps = total_env_steps / max(elapsed, 1e-3)
            print(
                f"[SuperMimic it={it:4d}/{args_cli.iterations} H={trainer.imag_horizon:2d}] "
                f"steps={total_env_steps/1e6:.2f}M sps={sps:,.0f} "
                f"rew={sum(ep_rews)/len(ep_rews):+.4f} dones={ep_dones} "
                f"wm_mse={wm_stats['wm_state_loss']:.5f} "
                f"bptt_ret={pi_stats['actor_return']:+.3f} "
                f"v_loss={pi_stats['critic_loss']:.4f} "
                f"t={elapsed:.1f}s",
                flush=True,
            )

        if it % 100 == 0:
            ckpt_path = os.path.join(args_cli.save_dir, f"SZTU_FSR213Humanoid_it{it}.pt")
            torch.save(
                {
                    "actor": trainer.policy.actor.state_dict(),
                    "critic": trainer.policy.critic.state_dict(),
                    "log_std": trainer.policy.log_std.detach().cpu(),
                    "wm": trainer.wm.state_dict(),
                    "obs_dim": env_cfg.observation_space,
                    "action_dim": env_cfg.action_space,
                },
                ckpt_path,
            )

    ckpt_path = os.path.join(args_cli.save_dir, "SZTU_FSR213Humanoid_supermimic.pt")
    torch.save(
        {
            "actor": trainer.policy.actor.state_dict(),
            "critic": trainer.policy.critic.state_dict(),
            "log_std": trainer.policy.log_std.detach().cpu(),
            "wm": trainer.wm.state_dict(),
            "obs_dim": env_cfg.observation_space,
            "action_dim": env_cfg.action_space,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint: {ckpt_path}", flush=True)
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()

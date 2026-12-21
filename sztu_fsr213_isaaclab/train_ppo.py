"""Baseline PPO trainer for SZTU_FSR213Humanoid on Isaac Lab 3.0."""

from __future__ import annotations

import argparse
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SZTU_FSR213Humanoid baseline PPO training")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--iterations", type=int, default=200)
parser.add_argument("--rollout_steps", type=int, default=24)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--minibatches", type=int, default=4)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--save_dir", type=str, default="logs/sztu_fsr213_ppo")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sztu_fsr213_isaaclab.sztu_fsr213_cfg import SZTU_FSR213HumanoidEnvCfg
from sztu_fsr213_isaaclab.sztu_fsr213_env import SZTU_FSR213HumanoidEnv
from sztu_fsr213_isaaclab.supermimic_wm import ActorCriticPolicy


def main():
    os.makedirs(args_cli.save_dir, exist_ok=True)
    env_cfg = SZTU_FSR213HumanoidEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env = SZTU_FSR213HumanoidEnv(cfg=env_cfg)

    device = torch.device(env.device)
    policy = ActorCriticPolicy(
        obs_dim=env_cfg.observation_space,
        state_dim=env_cfg.state_space,
        action_dim=env_cfg.action_space,
        hidden_dim=256,
        action_clip=env_cfg.clip_actions,
    ).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=args_cli.lr)

    T = args_cli.rollout_steps
    N = args_cli.num_envs
    gamma, lam, clip_eps = 0.98, 0.95, 0.2

    obs_buf = torch.zeros(T, N, env_cfg.observation_space, device=device)
    st_buf = torch.zeros(T, N, env_cfg.state_space, device=device)
    cmd_buf = torch.zeros(T, N, 3, device=device)
    la_buf = torch.zeros(T, N, env_cfg.action_space, device=device)
    act_buf = torch.zeros(T, N, env_cfg.action_space, device=device)
    logp_buf = torch.zeros(T, N, device=device)
    rew_buf = torch.zeros(T, N, device=device)
    done_buf = torch.zeros(T, N, device=device)
    val_buf = torch.zeros(T, N, device=device)

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    wm_state = env.extras["wm_state"].clone()
    cmd = env.extras["commands"].clone()
    last_action = torch.zeros(N, env_cfg.action_space, device=device)

    total_env_steps = 0
    t0 = time.time()

    for it in range(1, args_cli.iterations + 1):
        with torch.no_grad():
            for t in range(T):
                mean = policy.act_det(obs)
                std = torch.exp(torch.clamp(policy.log_std, -3.0, 0.5))
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                val = policy.value(wm_state, cmd, last_action)

                act_clip = torch.clamp(act, -env_cfg.clip_actions, env_cfg.clip_actions)
                obs_dict, rew, term, trunc, _ = env.step(act_clip)
                done = (term | trunc).float()

                obs_buf[t] = obs
                st_buf[t] = wm_state
                cmd_buf[t] = cmd
                la_buf[t] = last_action
                act_buf[t] = act
                logp_buf[t] = logp
                rew_buf[t] = rew
                done_buf[t] = done
                val_buf[t] = val

                obs = obs_dict["policy"]
                wm_state = env.extras["wm_state"].clone()
                cmd = env.extras["commands"].clone()
                last_action = torch.where(done.bool().unsqueeze(-1), torch.zeros_like(act_clip), act_clip)
                total_env_steps += N

            last_val = policy.value(wm_state, cmd, last_action)
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = 0.0
            for t in reversed(range(T)):
                next_val = last_val if t == T - 1 else val_buf[t + 1]
                nonterm = 1.0 - done_buf[t]
                delta = rew_buf[t] + gamma * next_val * nonterm - val_buf[t]
                last_gae = delta + gamma * lam * nonterm * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        obs_f = obs_buf.reshape(-1, env_cfg.observation_space)
        st_f = st_buf.reshape(-1, env_cfg.state_space)
        cmd_f = cmd_buf.reshape(-1, 3)
        la_f = la_buf.reshape(-1, env_cfg.action_space)
        act_f = act_buf.reshape(-1, env_cfg.action_space)
        logp_f = logp_buf.reshape(-1)
        adv_f = adv_buf.reshape(-1)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)
        ret_f = ret_buf.reshape(-1)

        total_batch = T * N
        mb = total_batch // args_cli.minibatches
        pg_losses, v_losses = [], []
        for _ in range(args_cli.epochs):
            perm = torch.randperm(total_batch, device=device)
            for i in range(args_cli.minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                mean = policy.act_det(obs_f[idx])
                std = torch.exp(torch.clamp(policy.log_std, -3.0, 0.5))
                dist = torch.distributions.Normal(mean, std)
                new_logp = dist.log_prob(act_f[idx]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()
                ratio = torch.exp(new_logp - logp_f[idx])
                surr1 = ratio * adv_f[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_f[idx]
                pg_loss = -torch.min(surr1, surr2).mean()
                v_pred = policy.value(st_f[idx], cmd_f[idx], la_f[idx])
                v_loss = F.mse_loss(v_pred, ret_f[idx])
                loss = pg_loss + v_loss - 0.005 * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())

        if it == 1 or it % 10 == 0 or it == args_cli.iterations:
            elapsed = time.time() - t0
            sps = total_env_steps / max(elapsed, 1e-3)
            print(
                f"[PPO it={it:4d}/{args_cli.iterations}] "
                f"steps={total_env_steps/1e6:.2f}M sps={sps:,.0f} "
                f"rew={rew_buf.mean().item():+.4f} dones={int(done_buf.sum().item())} "
                f"pg={sum(pg_losses)/len(pg_losses):+.4f} "
                f"v_loss={sum(v_losses)/len(v_losses):.4f} "
                f"t={elapsed:.1f}s",
                flush=True,
            )

    ckpt_path = os.path.join(args_cli.save_dir, "SZTU_FSR213Humanoid_ppo.pt")
    torch.save(
        {
            "actor": policy.actor.state_dict(),
            "critic": policy.critic.state_dict(),
            "log_std": policy.log_std.detach().cpu(),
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

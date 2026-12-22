"""SuperMimic-style Differentiable World Model + Analytic BPTT Trainer.

Adapted from HybridRobotics/supermimic (differentiable world model + short-horizon
imagined BPTT rollouts) for SZTU_FSR213Humanoid velocity-tracking locomotion on
Isaac Lab 3.0.

Key design:
  1. Single shared residual world model:  s_{t+1} = s_t + f_theta(norm(s_t), a_t)
     with running mean/std normalization + soft termination probability head.
  2. Multi-step autoregressive rollout loss (k=1..wm_rollout_steps) on real
     PhysX transitions stored in a GPU ring buffer.
  3. Co-training loop: collects short real Isaac Sim bursts, updates the world
     model, then optimizes the policy pi_phi with ANALYTIC GRADIENTS via BPTT
     through H-step imagined rollouts using the exact differentiable reward
     function `compute_reward_from_state` + critic value bootstrap V_psi(s_H).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...robots.biped import SZTU_FSR213HumanoidEnvCfg
from ...envs.velocity_env import build_obs_from_state_diff, compute_reward_from_state


class RunningNorm(nn.Module):
    """GPU running mean/std normalizer."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1])
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        self.mean += delta * (batch_count / tot)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / tot)
        self.var = m2 / tot
        self.count = tot

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps)

    def denorm_delta(self, dx: torch.Tensor) -> torch.Tensor:
        return dx * torch.sqrt(self.var + self.eps)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DifferentiableWorldModel(nn.Module):
    """Learned differentiable rigid-body dynamics + termination head."""

    def __init__(self, state_dim: int = 30, action_dim: int = 10, hidden_dim: int = 512, num_blocks: int = 3):
        super().__init__()
        self.state_norm = RunningNorm(state_dim)
        self.delta_norm = RunningNorm(state_dim)

        self.in_proj = nn.Linear(state_dim + action_dim, hidden_dim)
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.delta_head = nn.Linear(hidden_dim, state_dim)
        self.done_head = nn.Linear(hidden_dim, 1)

        # Small init so initial predictions stay near identity
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s_in = self.state_norm.norm(state)
        x = torch.cat([s_in, action], dim=-1)
        h = self.out_norm(self.blocks(self.in_proj(x)))
        ds_norm = self.delta_head(h)
        next_state = state + self.delta_norm.denorm_delta(ds_norm)

        # Re-project gravity vector softly onto unit sphere for SO(3) consistency
        g = next_state[:, 6:9]
        g_norm = torch.sqrt(torch.sum(g * g, dim=-1, keepdim=True) + 1e-6)
        next_state = torch.cat(
            [next_state[:, :6], g / g_norm, next_state[:, 9:]],
            dim=-1,
        )
        done_logit = self.done_head(h).squeeze(-1)
        return next_state, done_logit


class ActorCriticPolicy(nn.Module):
    """MLP Actor + asymmetric Value Critic for SZTU_FSR213Humanoid."""

    def __init__(
        self,
        obs_dim: int = 41,
        state_dim: int = 30,
        action_dim: int = 10,
        hidden_dim: int = 256,
        action_clip: float = 2.0,
    ):
        super().__init__()
        self.action_clip = float(action_clip)
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )
        # Critic sees privileged wm_state + cmd + last_action
        self.critic = nn.Sequential(
            nn.Linear(state_dim + 3 + action_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Start actor near zero (neutral standing pose) with calm exploration std
        nn.init.normal_(self.actor[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.5))

    def act_det(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(obs)) * self.action_clip

    def act_sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.act_det(obs)
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.5))
        eps = torch.randn_like(mean)
        return mean + std * eps, mean

    def value(self, state: torch.Tensor, cmd: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, cmd, last_action], dim=-1)
        return self.critic(x).squeeze(-1)


class SequenceReplayBuffer:
    """GPU ring buffer storing contiguous environment transitions for multi-step WM loss."""

    def __init__(self, capacity: int, num_envs: int, state_dim: int, action_dim: int, device: torch.device):
        self.capacity = capacity
        self.num_envs = num_envs
        self.device = device
        self.ptr = 0
        self.size = 0

        self.states = torch.zeros(capacity, num_envs, state_dim, device=device)
        self.next_states = torch.zeros(capacity, num_envs, state_dim, device=device)
        self.actions = torch.zeros(capacity, num_envs, action_dim, device=device)
        self.last_actions = torch.zeros(capacity, num_envs, action_dim, device=device)
        self.cmds = torch.zeros(capacity, num_envs, 3, device=device)
        self.dones = torch.zeros(capacity, num_envs, device=device)
        self.gait_phases = torch.zeros(capacity, num_envs, device=device)

    @torch.no_grad()
    def add(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        last_action: torch.Tensor,
        cmd: torch.Tensor,
        next_state: torch.Tensor,
        done: torch.Tensor,
        gait_phase: torch.Tensor | None = None,
    ):
        idx = self.ptr
        self.states[idx].copy_(state)
        self.actions[idx].copy_(action)
        self.last_actions[idx].copy_(last_action)
        self.cmds[idx].copy_(cmd)
        self.next_states[idx].copy_(next_state)
        self.dones[idx].copy_(done.float())
        if gait_phase is not None:
            self.gait_phases[idx].copy_(gait_phase)
        else:
            self.gait_phases[idx].zero_()
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample_sequences(self, batch_size: int, seq_len: int):
        """Sample valid contiguous sequences without crossing ring buffer wrap-around."""
        assert self.size > seq_len, "Not enough data in replay buffer yet"
        max_start = self.size - seq_len
        t_idx = torch.randint(0, max_start, (batch_size,), device=self.device)
        if self.size == self.capacity:
            t_idx = (self.ptr + t_idx) % self.capacity
        e_idx = torch.randint(0, self.num_envs, (batch_size,), device=self.device)

        states, next_states, actions, last_actions, cmds, dones, gait_phases = [], [], [], [], [], [], []
        for k in range(seq_len):
            tk = (t_idx + k) % self.capacity
            states.append(self.states[tk, e_idx])
            next_states.append(self.next_states[tk, e_idx])
            actions.append(self.actions[tk, e_idx])
            last_actions.append(self.last_actions[tk, e_idx])
            cmds.append(self.cmds[tk, e_idx])
            dones.append(self.dones[tk, e_idx])
            gait_phases.append(self.gait_phases[tk, e_idx])
        return (
            torch.stack(states, dim=0),
            torch.stack(actions, dim=0),
            torch.stack(last_actions, dim=0),
            torch.stack(cmds, dim=0),
            torch.stack(next_states, dim=0),
            torch.stack(dones, dim=0),
            torch.stack(gait_phases, dim=0),
        )


class SuperMimicTrainer:
    """Co-trains DifferentiableWorldModel and ActorCriticPolicy via short-horizon BPTT."""

    def __init__(
        self,
        env_cfg: SZTU_FSR213HumanoidEnvCfg,
        num_envs: int,
        device: torch.device,
        wm_lr: float = 3e-4,
        actor_lr: float = 3e-4,
        critic_lr: float = 5e-4,
        wm_horizon: int = 4,
        imag_horizon: int = 12,
        gamma: float = 0.98,
        lam: float = 0.95,
        buffer_capacity: int = 256,
    ):
        self.env_cfg = env_cfg
        self.dt = env_cfg.sim.dt * env_cfg.decimation
        self.device = device
        self.wm_horizon = wm_horizon
        self.imag_horizon = imag_horizon
        self.gamma = gamma
        self.lam = lam

        self.wm = DifferentiableWorldModel(
            state_dim=env_cfg.state_space,
            action_dim=env_cfg.action_space,
            hidden_dim=512,
            num_blocks=3,
        ).to(device)
        self.policy = ActorCriticPolicy(
            obs_dim=env_cfg.observation_space,
            state_dim=env_cfg.state_space,
            action_dim=env_cfg.action_space,
            hidden_dim=256,
            action_clip=env_cfg.clip_actions,
        ).to(device)
        self.buffer = SequenceReplayBuffer(
            capacity=buffer_capacity,
            num_envs=num_envs,
            state_dim=env_cfg.state_space,
            action_dim=env_cfg.action_space,
            device=device,
        )

        self.wm_opt = torch.optim.AdamW(self.wm.parameters(), lr=wm_lr, weight_decay=1e-4)
        self.actor_opt = torch.optim.Adam(
            list(self.policy.actor.parameters()) + [self.policy.log_std], lr=actor_lr
        )
        self.critic_opt = torch.optim.Adam(self.policy.critic.parameters(), lr=critic_lr)

    def update_world_model(self, num_updates: int = 16, batch_size: int = 1024) -> dict[str, float]:
        tot_state_loss, tot_done_loss = 0.0, 0.0
        for _ in range(num_updates):
            s_seq, a_seq, _, _, ns_seq, d_seq, _ = self.buffer.sample_sequences(batch_size, self.wm_horizon)
            s_pred = s_seq[0]
            state_loss = 0.0
            done_loss = 0.0
            for k in range(self.wm_horizon):
                ns_pred, done_logit = self.wm(s_pred, a_seq[k])
                # Normalized MSE on next_state
                err = self.wm.state_norm.norm(ns_pred) - self.wm.state_norm.norm(ns_seq[k])
                state_loss = state_loss + torch.mean(err.square())
                done_loss = done_loss + F.binary_cross_entropy_with_logits(done_logit, d_seq[k])
                # Stop gradient across resets in autoregressive rollout
                alive = (1.0 - d_seq[k]).unsqueeze(-1)
                s_pred = ns_pred * alive + ns_seq[k] * (1.0 - alive)
            loss = (state_loss + 0.1 * done_loss) / self.wm_horizon
            self.wm_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.wm.parameters(), 2.0)
            self.wm_opt.step()
            tot_state_loss += (state_loss / self.wm_horizon).item()
            tot_done_loss += (done_loss / self.wm_horizon).item()
        return {
            "wm_state_loss": tot_state_loss / num_updates,
            "wm_done_loss": tot_done_loss / num_updates,
        }

    def update_policy_bptt(self, num_updates: int = 8, batch_size: int = 1024) -> dict[str, float]:
        """Short-horizon analytic BPTT through the learned differentiable world model."""
        # Freeze WM params during actor backward (still propagates input grads!)
        for p in self.wm.parameters():
            p.requires_grad_(False)

        tot_actor_obj, tot_critic_loss = 0.0, 0.0
        for _ in range(num_updates):
            s_seq, _, la_seq, c_seq, _, _, gp_seq = self.buffer.sample_sequences(batch_size, 1)
            s = s_seq[0].detach()
            last_act = la_seq[0].detach()
            cmd = c_seq[0].detach()
            gait_phase = gp_seq[0].detach()
            is_moving = torch.norm(cmd[:, :3], dim=-1) > self.env_cfg.cmd_dead
            phase_inc = self.dt / self.env_cfg.gait_cycle_time_s

            imagined_states = [s]
            imagined_last_acts = [last_act]
            imagined_rews = []
            imagined_alive = []
            survival = torch.ones(batch_size, device=self.device)

            for _t in range(self.imag_horizon):
                obs = build_obs_from_state_diff(s, cmd, last_act, self.env_cfg, gait_phase=gait_phase)
                act, _ = self.policy.act_sample(obs)
                next_s, done_logit = self.wm(s, act)
                p_done = torch.sigmoid(done_logit)

                rew = compute_reward_from_state(next_s, act, last_act, cmd, self.env_cfg, self.dt)
                rew = rew + self.env_cfg.rew_termination * p_done

                imagined_rews.append(rew)
                imagined_alive.append(survival)
                survival = survival * (1.0 - p_done) * self.gamma

                last_act = act
                s = next_s
                gait_phase = torch.where(
                    is_moving, (gait_phase + phase_inc) % 1.0, torch.zeros_like(gait_phase)
                )
                imagined_states.append(s)
                imagined_last_acts.append(last_act)

            # Bootstrap value at horizon H
            v_last = self.policy.value(s, cmd, last_act)
            actor_obj = torch.zeros(batch_size, device=self.device)
            for t in range(self.imag_horizon):
                actor_obj = actor_obj + imagined_alive[t] * imagined_rews[t]
            actor_obj = actor_obj + survival * v_last
            actor_loss = -actor_obj.mean()

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(list(self.policy.actor.parameters()) + [self.policy.log_std], 1.0)
            self.actor_opt.step()

            # Critic update using TD(lambda) on detached imagined trajectory
            with torch.no_grad():
                vals = [
                    self.policy.value(imagined_states[t].detach(), cmd, imagined_last_acts[t].detach())
                    for t in range(self.imag_horizon + 1)
                ]
                targets = [None] * self.imag_horizon
                ret = vals[-1]
                for t in reversed(range(self.imag_horizon)):
                    r_t = imagined_rews[t].detach()
                    ret = r_t + self.gamma * ((1.0 - self.lam) * vals[t + 1] + self.lam * ret)
                    targets[t] = ret
                target_cat = torch.cat(targets, dim=0)
                st_cat = torch.cat([x.detach() for x in imagined_states[:-1]], dim=0)
                la_cat = torch.cat([x.detach() for x in imagined_last_acts[:-1]], dim=0)
                cmd_cat = cmd.repeat(self.imag_horizon, 1)

            pred_v = self.policy.value(st_cat, cmd_cat, la_cat)
            critic_loss = F.mse_loss(pred_v, target_cat)
            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.policy.critic.parameters(), 1.0)
            self.critic_opt.step()

            tot_actor_obj += actor_obj.mean().item()
            tot_critic_loss += critic_loss.item()

        for p in self.wm.parameters():
            p.requires_grad_(True)

        return {
            "actor_return": tot_actor_obj / num_updates,
            "critic_loss": tot_critic_loss / num_updates,
        }

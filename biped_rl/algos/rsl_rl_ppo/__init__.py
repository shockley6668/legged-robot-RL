"""Official Isaac Lab 3.0 + rsl_rl PPO baseline (gait clock, no IK imitation)."""

from ...registry import register_algo
from .trainer import run_loco_rsl_rl


@register_algo(
    "rsl_rl_ppo",
    description="Official rsl_rl PPO locomotion baseline with gait clock (no IK imitation)",
    backend="Isaac Lab 3.0 + rsl_rl",
    obs_dim=41,
    act_dim=10,
    default_iters=3000,
    default_experiment="biped_walk",
)
def run_rsl_rl_ppo(args, extra_argv: list[str]) -> None:
    run_loco_rsl_rl(args, extra_argv, use_imitation=False, label="rsl_rl_ppo")

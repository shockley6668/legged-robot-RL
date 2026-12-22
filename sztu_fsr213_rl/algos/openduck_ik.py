"""Open Duck-style analytic 2-link IK reference gait imitation + Sim2Real DR (default walking algo)."""

from __future__ import annotations

from ..registry import register_algo
from .rsl_rl_ppo import _run_loco_rsl_rl


@register_algo(
    "openduck_ik",
    description="rsl_rl PPO + Open Duck analytic IK reference gait + Sim2Real DR (recommended)",
    backend="Isaac Lab 3.0 + rsl_rl",
    obs_dim=41,
    act_dim=10,
    default_iters=3500,
    default_experiment="sztu_fsr213_humanoid",
)
def run_openduck_ik(args, extra_argv: list[str]) -> None:
    _run_loco_rsl_rl(args, extra_argv, use_imitation=True, label="openduck_ik")

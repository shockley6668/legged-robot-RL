"""Open Duck-style analytic 2-link IK reference gait imitation + Sim2Real DR (default walking algo)."""

from ...registry import register_algo
from .trainer import run_openduck_ik


register_algo(
    "openduck_ik",
    description="rsl_rl PPO + Open Duck analytic IK reference gait + Sim2Real DR (recommended)",
    backend="Isaac Lab 3.0 + rsl_rl",
    obs_dim=41,
    act_dim=10,
    default_iters=3500,
    default_experiment="biped_walk",
)(run_openduck_ik)

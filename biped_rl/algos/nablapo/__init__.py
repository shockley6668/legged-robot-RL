"""NablaPO first-order differentiable physics backend (sailab-ai/NablaPO)."""

from ...registry import register_algo
from .trainer import run_nablapo


register_algo(
    "nablapo",
    description="First-order policy optimization via exact differentiable MuJoCo/NablaEngine (JAX)",
    backend="NablaPO + JAX",
    obs_dim=41,
    act_dim=10,
    default_iters=2000,
    default_experiment="biped_nablapo",
)(run_nablapo)

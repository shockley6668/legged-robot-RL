"""Hardware-safe two-foot crouch-to-stand recovery policy (rsl_rl PPO)."""

from ...registry import register_algo
from .trainer import run_crouch_stand


register_algo(
    "crouch_stand",
    description="Hardware-safe two-foot crouch-to-stand policy (zero external assist, low peak torque)",
    backend="Isaac Lab 3.0 + rsl_rl",
    obs_dim=36,
    act_dim=10,
    default_iters=800,
    default_experiment="biped_crouch_stand",
)(run_crouch_stand)

"""SuperMimic differentiable world-model + BPTT experimental algorithm."""

import os
import runpy
import sys

from ...registry import register_algo


@register_algo(
    "supermimic",
    description="Experimental learned differentiable world-model + BPTT locomotion trainer",
    backend="Isaac Lab 3.0 + WM/BPTT",
    obs_dim=41,
    act_dim=10,
    default_iters=500,
    default_experiment="biped_supermimic",
)
def run_supermimic(args, extra_argv: list[str]) -> None:
    script = os.path.join(os.path.dirname(__file__), "runner.py")
    forwarded = [
        script,
        "--num_envs", str(args.num_envs),
        "--iterations", str(args.max_iterations),
        *extra_argv,
    ]
    sys.argv = forwarded
    runpy.run_path(script, run_name="__main__")

"""SuperMimic differentiable world-model + BPTT experimental algorithm adapter."""

from __future__ import annotations

import os
import runpy
import sys

from ..registry import register_algo


@register_algo(
    "supermimic",
    description="Experimental learned differentiable world-model + BPTT locomotion trainer",
    backend="Isaac Lab 3.0 + WM/BPTT",
    obs_dim=41,
    act_dim=10,
    default_iters=500,
    default_experiment="sztu_fsr213_supermimic",
)
def run_supermimic(args, extra_argv: list[str]) -> None:
    script = os.path.join(os.path.dirname(__file__), "_supermimic_runner.py")
    forwarded = [
        script,
        "--num_envs", str(args.num_envs),
        "--max_iterations", str(args.max_iterations),
        *extra_argv,
    ]
    sys.argv = forwarded
    runpy.run_path(script, run_name="__main__")

"""NablaPO first-order differentiable physics backend adapter (sailab-ai/NablaPO)."""

from __future__ import annotations

import shutil
import subprocess
import sys

from ..registry import register_algo


@register_algo(
    "nablapo",
    description="First-order policy optimization via exact differentiable MuJoCo/NablaEngine (JAX)",
    backend="NablaPO + JAX",
    obs_dim=41,
    act_dim=10,
    default_iters=2000,
    default_experiment="sztu_fsr213_nablapo",
)
def run_nablapo(args, extra_argv: list[str]) -> None:
    exe = shutil.which("nablapo-train")
    if exe is None:
        print(
            "[nablapo] 'nablapo-train' is not installed in the active environment.\n"
            "Install sailab-ai/NablaPO in a separate Python 3.12 + CUDA 12 venv, e.g.:\n"
            "  git clone https://github.com/sailab-ai/NablaPO && bash NablaPO/scripts/setup_env.sh\n"
            "Then invoke: python main.py --algo nablapo <config.toml> [extra nablapo-train flags]",
            file=sys.stderr,
        )
        raise SystemExit(2)
    cmd = [exe, *extra_argv]
    print(f"[nablapo] Executing: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

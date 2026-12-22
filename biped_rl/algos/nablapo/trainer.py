"""Adapter invoking sailab-ai/NablaPO inside a separate CUDA 12 JAX venv."""

from __future__ import annotations

import shutil
import subprocess
import sys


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

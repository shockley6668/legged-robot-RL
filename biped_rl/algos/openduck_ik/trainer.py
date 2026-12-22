"""Trainer entry point for Open Duck-style analytic IK gait imitation."""

from __future__ import annotations

from ..rsl_rl_ppo.trainer import run_loco_rsl_rl


def run_openduck_ik(args, extra_argv: list[str]) -> None:
    run_loco_rsl_rl(args, extra_argv, use_imitation=True, label="openduck_ik")

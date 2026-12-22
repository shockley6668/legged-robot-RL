#!/usr/bin/env python3
"""Unified LeRobot-style entry point for SZTU_FSR213Humanoid RL training.

Examples:
    python main.py --list-algos
    python main.py --algo openduck_ik --num_envs 4096 --max_iterations 3500 --run_name v6_sim2real
    python main.py --algo rsl_rl_ppo  --num_envs 4096 --max_iterations 3000 --run_name v3_baseline
    python main.py --algo crouch_stand --num_envs 4096 --max_iterations 800 --run_name crouch_v1
    python main.py --algo openduck_ik --resume checkpoints/SZTU_FSR213Humanoid_v5_graceful_openduck.pt --max_iterations 500
    python main.py --algo supermimic  --num_envs 1024 --max_iterations 500
    python main.py --algo nablapo     --help
"""

from __future__ import annotations

import argparse
import sys

from sztu_fsr213_rl.registry import get_algo, list_algos


def _build_base_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SZTU_FSR213Humanoid unified RL trainer (select algorithm via --algo)",
        add_help=True,
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="openduck_ik",
        help="Algorithm to run (use --list-algos to inspect all registered policies).",
    )
    parser.add_argument("--list-algos", action="store_true", help="List all registered algorithms and exit.")
    parser.add_argument("--num_envs", type=int, default=4096, help="Number of parallel environments.")
    parser.add_argument("--max_iterations", type=int, default=None, help="Training iterations (defaults to algo spec).")
    parser.add_argument("--num_steps_per_env", type=int, default=24, help="Rollout horizon per env per iteration.")
    parser.add_argument("--run_name", type=str, default=None, help="Run name suffix for logs.")
    parser.add_argument("--experiment_name", type=str, default=None, help="Experiment directory under logs/.")
    parser.add_argument("--resume", type=str, default="", help="Path to a resumable .pt checkpoint.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no_export_onnx", action="store_true", default=False, help="Skip ONNX export.")
    return parser


def _print_algos() -> None:
    specs = list_algos()
    print("Registered algorithms for SZTU_FSR213Humanoid:\n")
    print(f"  {'ALGO':16s} {'BACKEND':22s} {'OBS->ACT':10s} {'ITERS':6s}  DESCRIPTION")
    print("  " + "-" * 96)
    for spec in specs.values():
        dims = f"{spec.obs_dim}->{spec.act_dim}"
        print(f"  {spec.name:16s} {spec.backend:22s} {dims:10s} {spec.default_iters:<6d}  {spec.description}")


def main(argv: list[str] | None = None) -> int:
    parser = _build_base_parser()
    # Parse known args first so Isaac Lab AppLauncher args (--device, --kit_args, etc.) pass through cleanly.
    args, remaining = parser.parse_known_args(argv)
    if args.list_algos:
        _print_algos()
        return 0

    spec = get_algo(args.algo)
    if args.max_iterations is None:
        args.max_iterations = spec.default_iters
    if args.run_name is None:
        args.run_name = spec.name
    if args.experiment_name is None:
        args.experiment_name = spec.default_experiment

    print(f"[main] Launching algo='{spec.name}' ({spec.backend}) | envs={args.num_envs} iters={args.max_iterations}")
    spec.runner(args, remaining)
    return 0


if __name__ == "__main__":
    sys.exit(main())
